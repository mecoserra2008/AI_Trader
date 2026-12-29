"""SIGAUD panels (frozen at the premise commit). Read-only: data/research/casclong/by1h (BY1H), lake instruments and 1h
LAST bars, data/journal/live_xs_v3, research/desk/<date>/<HHMM>/xs.json.

House sigma (the comparator of TRT-SIGBIAS and AUD-SIG-YOUNG): tailx.data.house_frame, i.e. research.frame's
price-sanity filter, listing burn-in from the coin's first bar (30 days for first bars from 2023 on), enrich_bars and
add_robust_vol with no symbol (robust_bc, the stop spec in force = risk.sigma.sigma_risk at 1h); the 1h sigma of bar b
is sigma_rbc_next of the row before b (tailx.data.standardise); a bar is valid iff ret and sigma are finite, sigma > 0
and the previous row closes at b's open. The house 24 h sigma at a daily origin t is sqrt(24) x the 1h sigma of the bar
opening at t (known at t)."""

from __future__ import annotations

import gc
import glob
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C

AGE_BUCKETS = ((0, 30), (30, 90), (90, 180))
YOUNG_MAX_D = 180
SHRINK_K = 168.0             # w = n_h / (n_h + 168) (IDEATION-10, fixed a priori; TW-1)
POOL_MIN = 5                 # at least 5 other coins in the pool, else the all-young pool, else the origin is dropped


# ======================================================================================================== universe
def instrument_types(as_of_ms: int = C.ms(2026, 12, 29)) -> dict[str, str | None]:
    lk = C.lake()
    df = lk.read_asof("instruments", C.dt(as_of_ms), columns=["symbol", "category", "symbol_type"])
    df = df.filter(pl.col("category") == "linear")
    return dict(zip(df["symbol"].to_list(), df["symbol_type"].to_list(), strict=True))


def by1h_symbols() -> list[str]:
    return sorted(Path(p).stem for p in glob.glob(str(C.BY1H / "*.parquet")))


def universe() -> tuple[list[str], dict]:
    """BY1H perps minus TradFi (instruments symbol_type in stock / ETF / commodity / forex) minus SPYUSDT. A symbol the
    latest instruments snapshot does not list (delisted) is kept as crypto (every TradFi perp is a 2026 listing)."""
    ty = instrument_types()
    syms = by1h_symbols()
    keep, info = [], {"by1h": len(syms), "tradfi_dropped": 0, "excluded": 0, "not_in_instruments": 0, "types": {}}
    for s in syms:
        t = ty.get(s)
        info["types"][str(t)] = info["types"].get(str(t), 0) + 1
        if s in C.EXCLUDED:
            info["excluded"] += 1
            continue
        if t in C.TRADFI_TYPES:
            info["tradfi_dropped"] += 1
            continue
        if t is None:
            info["not_in_instruments"] += 1
        keep.append(s)
    info["kept"] = len(keep)
    return keep, info


def launches(symbols: list[str]) -> dict[str, tuple[int | None, str]]:
    """Listing time (stoptail.common.launch_sources: lake instruments launch_ts, else allperp universe.json launch_ms,
    else the first Bybit listing announcement). Listing time is a static fact of the contract, read as of 2026-12-29."""
    from ai_trader.research.stoptail.common import launch_sources

    return launch_sources(symbols, C.dt(C.ms(2026, 12, 29, 6)), C.lake())


# ==================================================================================================== BY1H per coin
def by1h_bars(sym: str) -> pl.DataFrame:
    h = pl.read_parquet(C.BY1H / f"{sym}.parquet", columns=["ts", "open", "high", "low", "close", "qv"])
    return h.sort("ts").unique("ts", keep="last").sort("ts")


def house_series(bars: pl.DataFrame) -> dict[str, np.ndarray]:
    """tailx.data.house_frame + standardise on BY1H bars (ts in ms, open / high / low / close)."""
    from ai_trader.research.tailx.data import house_frame, standardise

    b = bars.select(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                    pl.from_epoch(pl.col("ts") + C.H1, time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"),
                    "open", "high", "low", "close")
    return standardise(house_frame(b))


def coin_daily(sym: str, launch_ms: int | None) -> tuple[pl.DataFrame, list[dict]]:
    """Daily 00:00 UTC origins of one coin with a valid house sigma at t (bar opening at t valid). Columns: sym, t, s1
    (house 1h sigma for the bar at t), full (all 24 bars of [t, t + 24 h) valid), rv (sum of the 24 squared 1h log
    returns; NaN unless full), qv (BY1H quote volume of the window's bars), n_h (valid bars before t), age_d (days since
    launch, NaN if unknown), first_ms (first BY1H bar). Also per-segment 1h 4-sigma counts (valid bars, |z| > 4)."""
    raw = by1h_bars(sym)
    if raw.height < 24 * 40:
        return pl.DataFrame(), []
    s = house_series(raw)
    ev, ret, sig, z, v = s["ev"], s["ret"], s["sig"], s["z"], s["valid"]
    if len(ev) == 0 or not v.any():
        return pl.DataFrame(), []
    first_ms = int(raw["ts"][0])
    cv = np.r_[0, np.cumsum(v.astype(np.int64))]
    pos = {int(t): i for i, t in enumerate(ev)}
    qts = raw["ts"].to_numpy().astype(np.int64)
    qv = raw["qv"].fill_null(0.0).to_numpy().astype(float)
    qcs = np.r_[0.0, np.cumsum(qv)]
    d0 = -(-int(ev[0]) // C.DAY) * C.DAY
    rows = {k: [] for k in ("t", "s1", "full", "rv", "qv", "n_h")}
    for t in range(d0, C.BY1H_END - C.DAY + 1, C.DAY):
        i = pos.get(t)
        if i is None or not v[i]:
            continue
        j = i + 24
        full = bool(j <= len(ev) and int(ev[j - 1]) == t + 23 * C.H1 and v[i:j].all())
        rv = float(np.sum(ret[i:j] ** 2)) if full else float("nan")
        a, b = np.searchsorted(qts, t), np.searchsorted(qts, t + C.DAY)
        rows["t"].append(t)
        rows["s1"].append(float(sig[i]))
        rows["full"].append(full)
        rows["rv"].append(rv)
        rows["qv"].append(float(qcs[b] - qcs[a]))
        rows["n_h"].append(int(cv[i]))
    df = pl.DataFrame(rows, schema={"t": pl.Int64, "s1": pl.Float64, "full": pl.Boolean, "rv": pl.Float64, "qv": pl.Float64, "n_h": pl.Int64})
    age = (df["t"].to_numpy() - launch_ms) / C.DAY if launch_ms is not None else np.full(df.height, np.nan)
    df = df.with_columns(pl.lit(sym).alias("sym"), pl.Series("age_d", age, dtype=pl.Float64), pl.lit(first_ms).alias("first_ms"))
    z4 = []
    az = np.abs(np.nan_to_num(z))
    for seg, (lo, hi) in (("IS", C.IS_SEG), ("HO", C.HO_SEG)):
        m = v & (ev >= lo) & (ev < hi)
        z4.append({"sym": sym, "seg": seg, "n_valid": int(m.sum()), "n4": int((m & (az > 4.0)).sum())})
    return df.select("sym", "t", "s1", "full", "rv", "qv", "n_h", "age_d", "first_ms"), z4


def build_daily(limit: int | None = None) -> dict:
    """data/research/sigaud/daily.parquet and z4.parquet over the universe (one coin at a time, bounded memory)."""
    syms, uinfo = universe()
    if limit:
        syms = syms[:limit]
    L = launches(syms)
    parts, z4s = [], []
    for k, s in enumerate(syms):
        df, z4 = coin_daily(s, L[s][0])
        if df.height:
            parts.append(df)
            z4s += z4
        if k % 100 == 0:
            C.log(f"daily {k}/{len(syms)} {s}")
            gc.collect()
    D = pl.concat(parts) if parts else pl.DataFrame()
    D.write_parquet(C.guard(C.OUT / "daily.parquet"))
    pl.DataFrame(z4s).write_parquet(C.guard(C.OUT / "z4.parquet"))
    src = {}
    for s in syms:
        src[L[s][1]] = src.get(L[s][1], 0) + 1
    info = {"universe": uinfo, "coins_with_rows": int(D["sym"].n_unique()) if D.height else 0, "rows": D.height,
            "full_rows": int(D["full"].sum()) if D.height else 0, "launch_sources": src,
            "built": datetime.now().astimezone().isoformat(timespec="seconds")}
    C.save("build_daily.json", info)
    return info


def daily() -> pl.DataFrame:
    """The daily panel; age_d is null (not NaN) when the listing time is unknown."""
    return pl.read_parquet(C.OUT / "daily.parquet").with_columns(pl.col("age_d").fill_nan(None))


# ================================================================================================= AUD-SIG-YOUNG
def bucket_of(age: np.ndarray) -> np.ndarray:
    out = np.full(len(age), -1, np.int64)
    for k, (a, b) in enumerate(AGE_BUCKETS):
        out[(age >= a) & (age < b)] = k
    return out


def young_panel(D: pl.DataFrame) -> pl.DataFrame:
    """Coin-origins with age in [0, 180) d and a full window, with the house and the shrunk 24 h variance forecasts.
    Pool at t: median of ln sigma_24h over OTHER coins with a valid house sigma at t (known at t; no window condition)
    in the same age bucket; < POOL_MIN others -> all other coins aged [0, 180) d; still < POOL_MIN -> dropped.
    ln sigma_s = w ln sigma_house + (1 - w) ln sigma_pool, w = n_h / (n_h + 168)."""
    A = D.filter(pl.col("age_d").is_not_null() & (pl.col("age_d") >= 0) & (pl.col("age_d") < YOUNG_MAX_D))
    A = A.with_columns((0.5 * (pl.col("s1") ** 2 * 24).log()).alias("lsig"), pl.Series("bucket", bucket_of(A["age_d"].to_numpy())))
    out = []
    for (t,), g in A.group_by("t", maintain_order=False):
        ls, bk, full = g["lsig"].to_numpy(), g["bucket"].to_numpy(), g["full"].to_numpy()
        n = len(ls)
        pool = np.full(n, np.nan)
        src = np.zeros(n, np.int64)
        for i in range(n):
            if not full[i]:
                continue
            others = np.arange(n) != i
            same = others & (bk == bk[i])
            if same.sum() >= POOL_MIN:
                pool[i], src[i] = np.median(ls[same]), 1
            elif others.sum() >= POOL_MIN:
                pool[i], src[i] = np.median(ls[others]), 2
        out.append(g.with_columns(pl.Series("lpool", pool), pl.Series("pool_src", src)))
    if not out:
        return pl.DataFrame()
    Y = pl.concat(out).filter(pl.col("full") & pl.col("lpool").is_not_nan() & pl.col("lpool").is_not_null())
    w = Y["n_h"].to_numpy() / (Y["n_h"].to_numpy() + SHRINK_K)
    ls = w * Y["lsig"].to_numpy() + (1 - w) * Y["lpool"].to_numpy()
    return Y.with_columns(pl.Series("w", w), (2 * pl.col("lsig")).exp().alias("h_house"), pl.Series("h_shrunk", np.exp(2 * ls))).sort("t", "sym")


def qlike(rv: np.ndarray, h: np.ndarray, floor_h: np.ndarray) -> np.ndarray:
    """QLIKE = x - ln x - 1, x = (RV + 0.01 h_house) / h (the floor is common to both forecasts: PS-1 d)."""
    x = (rv + 0.01 * floor_h) / h
    return x - np.log(x) - 1.0


# ================================================================================================== AUD-XSV3-Q90
def journal_lines() -> tuple[list[dict], dict]:
    """Every xs3 journal line; the first logged line per forecast hour (what the card could print first)."""
    rows = []
    for f in sorted(C.XS3_JOURNAL.glob("20*.jsonl")):
        for r in C.jsonl(f):
            if str(r.get("id", "")).startswith("xs3-"):
                rows.append(r)
    by = {}
    for r in sorted(rows, key=lambda r: (r["forecast_hour"], r["logged_at"])):
        by.setdefault(r["forecast_hour"], r)
    info = {"lines": len(rows), "forecast_hours": len(by), "schemas": {}, "versions": {}}
    for r in by.values():
        info["schemas"][r.get("schema")] = info["schemas"].get(r.get("schema"), 0) + 1
        info["versions"][r.get("version")] = info["versions"].get(r.get("version"), 0) + 1
    return [by[k] for k in sorted(by)], info


def _ms_of(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


def token_lines(lines: list[dict]) -> pl.DataFrame:
    """One row per (line, present token): S, logged / data lags, close_ref, the printed bands (v3 / har q50 / q90 at 1h
    and 4h, in % of |r|), the 4h rel bands (bp)."""
    out = []
    for r in lines:
        S = _ms_of(r["forecast_hour"])
        lag = _ms_of(r["logged_at"]) - S
        dmax = _ms_of(r["data_max_ts"]) - S if r.get("data_max_ts") else None
        for t in r.get("tokens", []):
            if not t.get("present"):
                continue
            v = t.get("vol", {})
            rel = (t.get("rel") or {}).get("4h", {})
            row = {"id": r["id"], "sym": t["symbol"], "S": S, "lag_ms": lag, "dmax_ms": dmax, "close_ref": t.get("close_ref"),
                   "schema": r.get("schema"), "version": r.get("version")}
            for h in ("1h", "4h"):
                for head in ("v3", "har"):
                    q = (v.get(h) or {}).get(head) or [None] * 7
                    row[f"{head}_{h}_q50"], row[f"{head}_{h}_q90"] = q[3], q[5]
            aci = rel.get("aci_bp") or [None, None]
            qb = rel.get("q_bp") or [None, None, None]
            row["aci_lo"], row["aci_hi"], row["raw_lo"], row["raw_hi"] = aci[0], aci[1], qb[0], qb[2]
            out.append(row)
    return pl.DataFrame(out, infer_schema_length=None)


def xs_tokens(lines: list[dict]) -> list[str]:
    s = set()
    for r in lines:
        s |= {t["symbol"] for t in r.get("tokens", [])}
    return sorted(s - C.EXCLUDED)


def lake_closes(symbols: list[str], lo_ms: int, hi_ms: int, as_of_ms: int = C.XS_READ_AS_OF) -> dict[str, dict[int, float]]:
    """1h LAST closes keyed by close time (event_ts + 1 h) in [lo, hi]: {sym: {close_ms: close}}."""
    lk = C.lake()
    b = lk.read_asof("bars", C.dt(as_of_ms), symbols=symbols, start=C.dt(lo_ms - C.H1),
                     filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["symbol", "event_ts", "close", "known_ts"])
    b = b.with_columns((pl.col("event_ts").dt.epoch("ms") + C.H1).alias("ct")).filter((pl.col("ct") >= lo_ms) & (pl.col("ct") <= hi_ms))
    out: dict[str, dict[int, float]] = {}
    for s, ct, c in b.select("symbol", "ct", "close").iter_rows():
        out.setdefault(s, {})[int(ct)] = float(c)
    return out


def realised(T: pl.DataFrame, closes: dict[str, dict[int, float]], ref_col: str = "close_ref", start_col: str = "S") -> pl.DataFrame:
    """Add r1 / r4 = 100 |ln(C(start + h) / ref)| (NaN if the close is missing or the window ends after XS_END)."""
    syms, st, ref = T["sym"].to_list(), T[start_col].to_numpy().astype(np.int64), T[ref_col].to_numpy().astype(float)
    res = {}
    for h in (1, 4):
        a = np.full(T.height, np.nan)
        for k in range(T.height):
            end = int(st[k]) + h * C.H1
            if end > C.XS_END or not np.isfinite(ref[k]) or ref[k] <= 0:
                continue
            c = closes.get(syms[k], {}).get(end)
            if c is not None and c > 0:
                a[k] = 100 * abs(math.log(c / ref[k]))
        res[f"r{h}"] = a
    return T.with_columns(pl.Series("r1", res["r1"]), pl.Series("r4", res["r4"]))


def signed_rel(T: pl.DataFrame, closes: dict[str, dict[int, float]]) -> np.ndarray:
    """4h relative realised return in bp (xs_v3.relative_realised over the line's present tokens with a close)."""
    from ai_trader.live.xs_v3 import relative_realised

    out = np.full(T.height, np.nan)
    for (_id,), g in T.with_row_index("k").group_by("id"):
        k = g["k"].to_numpy()
        R = np.array([math.log(closes.get(s, {}).get(int(S) + 4 * C.H1, np.nan) / cr) if cr and int(S) + 4 * C.H1 <= C.XS_END else np.nan
                      for s, S, cr in zip(g["sym"].to_list(), g["S"].to_list(), g["close_ref"].to_list(), strict=True)])
        out[k] = 1e4 * relative_realised(R, np.isfinite(R))
    return out


def snapshots() -> tuple[pl.DataFrame, dict]:
    """research/desk/<date>/<HHMM>/xs.json: one row per (snapshot, token with a v3 sub-block): T (as_of), Tf (bar_close),
    the printed line id / age, printed vol_1h_q90_pct / vol_4h_q90_pct (xs.py rounds them to 3 decimals)."""
    rows, info = [], {"files": 0, "no_v3_block": 0, "with_v3": 0}
    for p in sorted(glob.glob(str(C.DESK / "20*" / "*" / "xs.json"))):
        info["files"] += 1
        j = C.read_json(Path(p), {}) or {}
        v3 = j.get("v3")
        if not v3 or not j.get("bar_close"):
            info["no_v3_block"] += 1
            continue
        info["with_v3"] += 1
        T, Tf = _ms_of(j["as_of"]), _ms_of(j["bar_close"])
        for t in j.get("tokens", []):
            q = t.get("v3") or {}
            if q.get("vol_4h_q90_pct") is None and q.get("vol_1h_q90_pct") is None:
                continue
            rows.append({"file": str(Path(p).relative_to(C.ROOT)).replace("\\", "/"), "T": T, "Tf": Tf, "id": v3.get("id"),
                         "age_min": v3.get("age_min"), "sym": t["symbol"], "p_1h_q90": q.get("vol_1h_q90_pct"), "p_4h_q90": q.get("vol_4h_q90_pct")})
    return pl.DataFrame(rows, infer_schema_length=None), info


def pilot_closes(symbols: list[str], lo_ms: int, hi_ms: int) -> dict[str, dict[int, float]]:
    return lake_closes(symbols, lo_ms, hi_ms, as_of_ms=hi_ms + C.H1)


def placebo_exceed(closes: dict[str, dict[int, float]], lo_ms: int, hi_ms: int, h: int = 4, look_d: int = 30) -> pl.DataFrame:
    """Off-target power pilot (before the journal starts): per token-hour S in [lo, hi), y = 1{|r_h| > the token's
    trailing q90 of |r_h| over windows that closed by S (look_d days)}; day = S // DAY."""
    out = []
    for s, cl in closes.items():
        ts = np.array(sorted(cl), np.int64)
        c = np.array([cl[t] for t in ts])
        idx = {int(t): i for i, t in enumerate(ts)}
        r = np.full(len(ts), np.nan)
        for i, t in enumerate(ts):
            j = idx.get(int(t) + h * C.H1)
            if j is not None:
                r[i] = abs(math.log(c[j] / c[i]))
        for i, S in enumerate(ts):
            if S < lo_ms or S >= hi_ms or not np.isfinite(r[i]):
                continue
            past = (ts + h * C.H1 <= S) & (ts >= S - look_d * C.DAY) & np.isfinite(r)
            if past.sum() < 24 * 10:
                continue
            out.append({"sym": s, "S": int(S), "y": float(r[i] > np.quantile(r[past], 0.9)), "day": int(S // C.DAY)})
    return pl.DataFrame(out)
