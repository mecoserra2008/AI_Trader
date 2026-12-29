"""REP-AS1-TF: H-AS1 on the TradFi perps, with H-AS1's frozen function.

FROZEN CODE. untested2.flow3s.as1 runs unmodified (its source sha256 is checked against repl.as1f.AS1_SHA256 before every
run); only module names are re-pointed, as repl.as1f does: PERPS -> the TradFi list, load -> a loader that reads each
symbol's flow_3s candles day by day from the lake (Lake.read_asof over one hive day directory, U.DayPart; the data/archive
copy is used for a day the lake no longer holds), save_json -> an in-memory capture (UNTESTED-2's outputs are never
written). START / END / PART_B are H-AS1's (2026-11-07 / 12-29 / 12-03).

The loader also hands each symbol's grid to `symbol_rows`, which repeats as1's per-symbol event code line for line and keeps
per (symbol, UTC hour, session arm) sums, so that (i) H-AS1's registered statistic can be rebuilt from the table and must
equal as1's own output (the replica check), (ii) the corrected pooling, the symbol-day bootstrap and the session arms can be
computed without a second pass over 3 s data, and nothing larger than the table is written (< 5 MB).

STATISTICS (per part):
  parent      H-AS1's statistic as published: per symbol-hour mean markout with NaN propagation (polars mean), pooled per hour
              over symbols (NaN propagates), Newey-West lag 2 over the finite hours (as1's own output).
  corrected   COSTAUD / MICRO's corrected pooling: per symbol-hour mean over events with a finite markout, pooled per hour
              equal-weight over symbols that have one, mean over hours. Symbol-day cluster bootstrap (B 2,000) for lb95 /
              ub95 / p; Newey-West (lag 2) on the pooled hourly series as the analytic companion; the event-weighted mean
              with a CR1 symbol-day clustered SE reported.
"""

from __future__ import annotations

import hashlib
import inspect
import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

AS_H = (3, 30, 60, 300)


def check_frozen() -> str:
    from ai_trader.research.repl.as1f import AS1_SHA256
    from ai_trader.research.untested2 import flow3s as U

    h = hashlib.sha256(inspect.getsource(U.as1).encode("utf-8")).hexdigest()
    if h != AS1_SHA256:
        raise SystemExit(f"TFREP: untested2.flow3s.as1 changed (sha256 {h} != {AS1_SHA256})")
    return h


# ============================================================================ data: the 3 s grid of one symbol
class DirPart:
    """U.DayPart on an explicit hive day directory (the lake's or the archive's copy of one flow_3s day)."""

    def __init__(self, lake, d):
        self._lake = lake
        self._dir = d

    def __getattr__(self, name):
        return getattr(self._lake, name)

    def exists(self) -> bool:
        return self._dir.is_dir() and any(self._dir.glob("*.parquet"))

    def _glob(self, table: str) -> str:
        assert table == "flow_3s", table
        return self._dir.as_posix() + "/*.parquet"

    def read_asof(self, table, as_of, **kw):
        from ai_trader.storage.lake import Lake

        return Lake.read_asof(self, table, as_of, **kw)


def day_dir(day: datetime, category: str = "linear"):
    """The lake's day directory, else the archive's (read-only either way); None if neither holds the day."""
    rel = ("flow_3s", "venue=bybit", f"category={category}", f"date={day.date().isoformat()}")
    for root in (C.LAKE, C.ARCHIVE):
        d = root.joinpath(*rel)
        if d.is_dir() and any(d.glob("*.parquet")):
            return d
    return None


def lake_loader(read_as_of_ms: int = C.READ_AS_OF, stats: dict | None = None):
    """A replacement for untested2.flow3s.load(cat, sym): the same output (one symbol's candles on the full 3 s grid of
    [U.START, U.END), missing candles null), built from per-day point-in-time lake reads instead of UNTESTED-2's cache."""
    from ai_trader.research.untested2 import flow3s as U
    from ai_trader.storage.lake import Lake

    lake = Lake()
    try:
        lake.con.execute("SET threads = 1")
        lake.con.execute("SET memory_limit = '600MB'")
    except Exception:  # noqa: BLE001
        pass
    as_of = C.dt(read_as_of_ms)

    def load(cat: str, sym: str) -> pl.DataFrame:
        parts, kmax = [], None
        day = U.START
        while day < U.END:
            d = day_dir(day, cat)
            if d is not None:
                df = DirPart(lake, d).read_asof("flow_3s", as_of, symbols=[sym], start=day, end=day + timedelta(days=1),
                                                filters={"venue": "bybit", "category": cat}, columns=U.COLS[cat])
                if df.height:
                    k = df["known_ts"].max()
                    kmax = k if kmax is None or k > kmax else kmax
                    parts.append(df.drop("known_ts"))
            day += timedelta(days=1)
        if stats is not None:
            stats[sym] = {"days_with_rows": len(parts), "max_known_ts": str(kmax) if kmax is not None else None}
        if not parts:
            return pl.DataFrame()
        # from here on exactly untested2.flow3s.load
        d = pl.concat(parts, how="vertical_relaxed").drop("symbol")
        d = d.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).sort("ms").unique("ms", keep="last", maintain_order=True)
        s0, s1 = int(U.START.timestamp() * 1000), int(U.END.timestamp() * 1000)
        g = pl.DataFrame({"ms": np.arange(s0, s1, U.S3, dtype=np.int64)})
        return g.join(d.drop("event_ts"), on="ms", how="left").sort("ms")

    return load


# ============================================================================ the per-symbol replica table
def symbol_rows(sym: str, d: pl.DataFrame) -> pl.DataFrame:
    """as1's per-symbol event code, line for line, aggregated per (symbol, hour, arm): n events; per horizon h the sum and
    count of finite markouts and a flag 'some markout is not finite' (as1's polars hourly mean is then NaN)."""
    from ai_trader.research.untested2 import flow3s as U

    ms = d["ms"].to_numpy()
    mid = U.usable_mid(d)
    cov = d["book_cov"].cast(pl.Float64).fill_null(0.0).to_numpy()
    ofi = d["ofi"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    ofi_v = np.where(cov >= 0.5, ofi, np.nan)
    mu, sd = U.roll_stats(ofi_v, 1200, 600)
    with np.errstate(all="ignore"):
        z = (ofi_v - mu) / sd
    ev = np.flatnonzero(np.isfinite(z) & (np.abs(z) >= 2) & (sd > 0) & np.isfinite(mid) & (ofi_v != 0))
    lm = np.log(mid)
    sign = np.sign(ofi_v[ev])
    t = ms[ev].astype(np.int64)
    if len(ev) == 0:
        return pl.DataFrame()
    arm = np.where(C.session_of(t) == "us_cash", "cash", "off").astype(str)
    cols = {"hour": t // C.H1, "arm": arm}
    for h, k in U.AS_H.items():
        j = ev + k
        okj = j < len(lm)
        m = np.full(len(ev), np.nan)
        m[okj] = sign[okj] * 1e4 * (lm[j[okj]] - lm[ev[okj]])
        cols[f"m{h}"] = m
    e = pl.DataFrame(cols)
    aggs = [pl.len().alias("n")]
    for h in AS_H:
        f = pl.col(f"m{h}").is_finite()
        aggs += [pl.when(f).then(pl.col(f"m{h}")).otherwise(0.0).sum().alias(f"s{h}"), f.sum().cast(pl.Int64).alias(f"nv{h}"),
                 (~f).any().alias(f"nan{h}")]
    return e.group_by(["hour", "arm"]).agg(aggs).with_columns(pl.lit(sym).alias("symbol")).sort(["hour", "arm"])


def run_frozen(perps, loader=None, read_stats: dict | None = None) -> tuple[dict, pl.DataFrame]:
    """untested2.flow3s.as1 with PERPS / load / save_json re-pointed; returns (as1's own result, the replica table)."""
    from ai_trader.research.untested2 import flow3s as U

    check_frozen()
    rows, cap = [], {}
    base_load = loader if loader is not None else U.load

    def hook(cat: str, sym: str) -> pl.DataFrame:
        d = base_load(cat, sym)
        if d.height:
            r_ = symbol_rows(sym, d)
            if r_.height:
                rows.append(r_)
        C.log("as1 load", sym, d.height)
        return d

    saved = (U.PERPS, U.load, U.save_json)
    U.PERPS, U.load, U.save_json = list(perps), hook, (lambda name, obj: cap.setdefault(name, obj))
    try:
        r = U.as1()
    finally:
        U.PERPS, U.load, U.save_json = saved
    T = pl.concat(rows, how="vertical_relaxed") if rows else pl.DataFrame()
    return r, T


# ============================================================================ statistics from the table
def part_label(hour: np.ndarray, part_b_ms: int) -> np.ndarray:
    return np.where(np.asarray(hour, np.int64) * C.H1 < part_b_ms, "A", "B")


def symbol_hour(T: pl.DataFrame) -> pl.DataFrame:
    """Collapse the arm dimension: per (symbol, hour) sums (the parent statistic's unit)."""
    aggs = [pl.col("n").sum()]
    for h in AS_H:
        aggs += [pl.col(f"s{h}").sum(), pl.col(f"nv{h}").sum(), pl.col(f"nan{h}").any()]
    return T.group_by(["symbol", "hour"]).agg(aggs).sort(["symbol", "hour"])


def parent_stat(T: pl.DataFrame, part_b_ms: int) -> dict:
    """H-AS1's registered statistic from the table (must equal as1's output)."""
    from ai_trader.research.untested1.common import nw_t

    H = symbol_hour(T)
    mcols = [pl.when(pl.col(f"nan{h}")).then(float("nan")).otherwise(pl.col(f"s{h}") / pl.col(f"nv{h}")).alias(f"m{h}") for h in AS_H]
    H = H.with_columns(mcols).with_columns(pl.Series("part", part_label(H["hour"].to_numpy(), part_b_ms)))
    out = {}
    for part in ("A", "B", "all"):
        sub = H if part == "all" else H.filter(pl.col("part") == part)
        pooled = sub.group_by("hour").agg([pl.col(f"m{h}").mean() for h in AS_H]).sort("hour")
        res = {f"h{h}": nw_t(pooled[f"m{h}"].to_numpy(), 2) for h in AS_H}
        res["n_events"] = int(sub["n"].sum())
        out[part] = res
    return out


def compare_parent(frozen: dict, mine: dict, tol: float = 1e-9) -> dict:
    diffs = {}
    for part in ("A", "B", "all"):
        for h in AS_H:
            for k in ("mean", "t", "n"):
                a, b = frozen[part][f"h{h}"][k], mine[part][f"h{h}"][k]
                if a is None or b is None or (isinstance(a, float) and not math.isfinite(a)):
                    ok = (a is None and b is None) or (isinstance(a, float) and isinstance(b, float) and not math.isfinite(a) and not math.isfinite(b))
                    diffs[f"{part}.h{h}.{k}"] = 0.0 if ok else float("inf")
                else:
                    diffs[f"{part}.h{h}.{k}"] = abs(float(a) - float(b))
        diffs[f"{part}.n_events"] = abs(frozen[part]["n_events"] - mine[part]["n_events"])
    worst = max(diffs.values()) if diffs else float("inf")
    return {"max_abs_diff": worst, "pass": bool(worst <= tol), "n_compared": len(diffs)}


def corrected_rows(T: pl.DataFrame, h: int, arm: str | None = None) -> pl.DataFrame:
    """Rows (symbol, hour, day, m, nv, s) with nv > 0 at horizon h; arm None pools both arms."""
    q = T if arm is None else T.filter(pl.col("arm") == arm)
    g = q.group_by(["symbol", "hour"]).agg(pl.col(f"s{h}").sum().alias("s"), pl.col(f"nv{h}").sum().alias("nv"))
    g = g.filter(pl.col("nv") > 0).with_columns((pl.col("s") / pl.col("nv")).alias("m"), (pl.col("hour") * C.H1 // C.DAY).alias("day"))
    return g.sort(["symbol", "hour"])


def corrected_point(R: pl.DataFrame) -> tuple[float | None, np.ndarray]:
    """Equal-weight pool per hour over symbols, mean over hours; returns (stat, hourly series)."""
    if R.height == 0:
        return None, np.array([])
    p = R.group_by("hour").agg(pl.col("m").mean()).sort("hour")["m"].to_numpy()
    return (float(p.mean()) if len(p) else None), p


def boot_corrected(R: pl.DataFrame, B: int = C.N_BOOT, seed: int = C.SEED, chunk: int = 100) -> np.ndarray:
    """Symbol-day cluster bootstrap of the corrected statistic: draw symbol-days with replacement; a row's weight is its
    symbol-day's draw count; pooled hour mean = weighted mean of the symbol-hour means; statistic = mean over the hours
    with positive weight."""
    from scipy import sparse

    if R.height == 0:
        return np.array([])
    sd_key = (R["symbol"] + "|" + R["day"].cast(pl.Utf8)).to_numpy()
    _, sd_idx = np.unique(sd_key, return_inverse=True)
    G = int(sd_idx.max() + 1)
    _, h_idx = np.unique(R["hour"].to_numpy(), return_inverse=True)
    nh = int(h_idx.max() + 1)
    m = R["m"].to_numpy().astype(float)
    n = len(m)
    Hm = sparse.csr_matrix((np.ones(n), (h_idx, np.arange(n))), shape=(nh, n))
    rng = np.random.default_rng(seed)
    out = []
    done = 0
    while done < B:
        b = min(chunk, B - done)
        draws = rng.integers(0, G, size=(b, G))
        cnt = np.zeros((b, G))
        np.add.at(cnt, (np.repeat(np.arange(b), G), draws.ravel()), 1.0)
        W = cnt[:, sd_idx]                      # b x n
        num = (Hm @ (W * m).T)                  # nh x b
        den = (Hm @ W.T)
        with np.errstate(divide="ignore", invalid="ignore"):
            pooled = np.where(den > 0, num / den, np.nan)
        out.append(np.nanmean(pooled, axis=0))
        done += b
    return np.concatenate(out)


def event_cluster_ols(R: pl.DataFrame) -> dict:
    """Event-weighted mean markout (sum s / sum nv) with a CR1 symbol-day clustered SE; normal one-sided p of > 0."""
    if R.height == 0:
        return {"mean": None, "se": None, "p_gt0": None, "G": 0}
    g = R.group_by(["symbol", "day"]).agg(pl.col("s").sum(), pl.col("nv").sum())
    S, N = g["s"].to_numpy().astype(float), g["nv"].to_numpy().astype(float)
    mean = float(S.sum() / N.sum())
    e = S - mean * N
    G = len(S)
    se = float(math.sqrt(G / max(G - 1, 1) * float(e @ e)) / N.sum()) if G > 1 else float("nan")
    p = float(0.5 * math.erfc((mean / se) / math.sqrt(2))) if se and math.isfinite(se) and se > 0 else None
    return {"mean": mean, "se": se, "p_gt0": p, "G": G, "n_events": int(N.sum())}


def corrected_stats(R: pl.DataFrame, seed: int, point_min: float, B: int = C.N_BOOT) -> dict:
    """The registered part statistic: point, symbol-day bootstrap 90 % band (one-sided 95 % bounds), p = P*(stat <= 0),
    pass iff lb95 > 0 and p < 0.05, fail iff ub95 < point_min; NW companion; event-weighted CR1 companion."""
    from ai_trader.research.untested1.common import nw_t

    pt, series = corrected_point(R)
    if pt is None:
        return {"point": None, "pass": False, "fail": False, "p": 1.0, "p_an": 1.0, "n_rows": 0}
    dr = boot_corrected(R, B, seed)
    d = dr[np.isfinite(dr)]
    lb, ub = (float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))) if len(d) else (None, None)
    p = float((1 + np.sum(d <= 0.0)) / (len(d) + 1)) if len(d) else 1.0
    p_contra = float((1 + np.sum(d >= point_min)) / (len(d) + 1)) if len(d) else 1.0
    nw = nw_t(series, 2)
    return {"point": pt, "lb95": lb, "ub95": ub, "p": p, "p_contra": p_contra, "boot_sd": float(np.std(d, ddof=1)) if len(d) > 1 else None,
            "p_an": nw["p_gt"], "nw": nw, "event_weighted": event_cluster_ols(R), "n_hours": int(len(series)),
            "n_rows": int(R.height), "n_symbols": int(R["symbol"].n_unique()), "n_symbol_days": int(R.select(["symbol", "day"]).unique().height),
            "point_ge_min": bool(pt >= point_min), "pass": bool(lb is not None and lb > 0 and p < 0.05),
            "fail": bool(ub is not None and ub < point_min)}


def stats_by_part(T: pl.DataFrame, part_b_ms: int, h: int = 30, arm: str | None = None, seed: int = C.SEED,
                  point_min: float = 0.1, parts=("A", "B")) -> dict:
    R = corrected_rows(T, h, arm)
    R = R.with_columns(pl.Series("part", part_label(R["hour"].to_numpy(), part_b_ms)))
    return {p: corrected_stats(R.filter(pl.col("part") == p), seed + 10 * i, point_min) for i, p in enumerate(parts)}


def now_iso() -> str:
    return datetime.now(UTC).isoformat()
