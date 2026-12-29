"""H-MEC-WICK (and the shared unit pass for RISKTRT's H-TRT-MARKGAP): READAUD's MEC-MARK units with outcomes after the
crossing hour.

Units (readaud.mark.units, unchanged; checked equal in the premise): entry at every 1h close E (lake 1h last close), stop at
E exp(-/+ k sigma_1h), sigma_1h = sd of the previous 168 hourly last log returns (>= 120 finite), k in {1.5, 2.5, 4}, long and
short; path = bars i+1 .. i+72 of last (low / high) and mark (low / high); fl / fm = first bar (1-based) whose last / mark
extreme crosses the stop (0 = never). Hour resolution only (lake 1h bars; mark from 2026-10-01).

Crossing types: last-only = fl > 0 and (fm = 0 or fm > fl) (last crosses in an hour where mark does not); both = fl > 0 and
fm = fl. Outcome: last close on the safe side of the stop (long: close > stop; short: close < stop) at the close of bar fl + 1
(+1h: the first close after the crossing hour's close) and fl + 4 (+4h). Descriptive: the crossing bar's own close (h0).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view as swv

from ai_trader.research.repl2b import common as C

KS = (1.5, 2.5, 4.0)
HMAX = 72
EXTRA = 4
SIG_W = 168
SIG_MIN = 120
AS_OF = C.utc(2026, 12, 29, 9, 0)
PART_A = (C.utc(2026, 10, 8), C.utc(2026, 11, 15))     # READAUD MEC-MARK's split
PART_B0 = C.utc(2026, 11, 15)
BAR = 0.10
B_BOOT = 2000


def units_ext(sym: str, last: pl.DataFrame, mark: pl.DataFrame) -> list[dict]:
    """readaud.mark.units plus the outcome closes (bars fl, fl + 1, fl + 4) and the crossing bar's open time."""
    from ai_trader.research.readaud import mark as M

    grid, a = M._aligned(last, mark)
    n = len(grid)
    if n < SIG_W + HMAX + EXTRA + 2:
        return []
    lc = np.log(a["close"])
    r = np.r_[np.nan, np.diff(lc)]
    out = []
    R = swv(r, SIG_W)[: n - SIG_W + 1]
    ent = np.arange(SIG_W - 1, n)
    fin = np.isfinite(R)
    cnt = fin.sum(axis=1)
    with np.errstate(invalid="ignore"):
        mu = np.where(fin, R, 0).sum(axis=1) / np.maximum(cnt, 1)
        var = (np.where(fin, (R - mu[:, None]) ** 2, 0).sum(axis=1)) / np.maximum(cnt - 1, 1)
    sig = np.where(cnt >= SIG_MIN, np.sqrt(var), np.nan)
    keep = ent + HMAX + EXTRA < n
    ent, sig = ent[keep], sig[keep]
    E = a["close"][ent]
    paths = {k: swv(a[k][1:], HMAX)[ent] for k in ("low", "high", "low_m", "high_m")}
    complete = np.all([np.isfinite(paths[k]).all(axis=1) for k in paths], axis=0) & np.isfinite(sig) & np.isfinite(E) & (sig > 0)
    cl = a["close"]
    for k in KS:
        for side in ("long", "short"):
            lg = side == "long"
            stop = E * np.exp((-1 if lg else 1) * k * sig)
            fl = M.first_cross(paths["low" if lg else "high"], stop, lg)
            fm = M.first_cross(paths["low_m" if lg else "high_m"], stop, lg)
            m = complete & ((fl > 0) | (fm > 0))
            for i in np.where(m)[0]:
                row = {"symbol": sym, "t": int(grid[ent[i]]), "k": k, "side": side, "fl": int(fl[i]), "fm": int(fm[i]),
                       "stop": float(stop[i]), "sig": float(sig[i])}
                if fl[i] > 0:
                    j = ent[i] + int(fl[i])
                    row.update({"t_cross": int(grid[j]), "c0": float(cl[j]), "c1": float(cl[j + 1]), "c4": float(cl[j + 4])})
                out.append(row)
    return out


def build(as_of=AS_OF) -> pl.DataFrame:
    from ai_trader.research.readaud import common as RC

    types = RC.lake_symbol_types(as_of)
    last = RC.lake_bars("last", None, C.utc(2026, 9, 20), as_of=as_of)
    mark = RC.lake_bars("mark", None, C.utc(2026, 10, 1), as_of=as_of)
    rows = []
    for (sym,), gm in mark.group_by(["symbol"]):
        gl = last.filter(pl.col("symbol") == sym)
        if gl.height == 0:
            continue
        rows += units_ext(sym, gl.select("event_ts", "close", "high", "low"), gm.select("event_ts", "close", "high", "low"))
    df = pl.DataFrame(rows, infer_schema_length=None)
    df = df.with_columns(pl.col("symbol").map_elements(lambda s: "tradfi" if RC.is_tradfi(s, types) else "crypto", return_dtype=pl.Utf8).alias("cls"),
                         (pl.col("fl") != pl.col("fm")).alias("dis"))
    lg = pl.col("side") == "long"
    df = df.with_columns(
        pl.when((pl.col("fl") > 0) & ((pl.col("fm") == 0) | (pl.col("fm") > pl.col("fl")))).then(pl.lit("last_only"))
          .when((pl.col("fl") > 0) & (pl.col("fm") == pl.col("fl"))).then(pl.lit("both"))
          .when((pl.col("fm") > 0) & ((pl.col("fl") == 0) | (pl.col("fl") > pl.col("fm")))).then(pl.lit("mark_first"))
          .otherwise(pl.lit("none")).alias("ctype"),
        pl.when(lg).then(pl.col("c0") > pl.col("stop")).otherwise(pl.col("c0") < pl.col("stop")).alias("safe0"),
        pl.when(lg).then(pl.col("c1") > pl.col("stop")).otherwise(pl.col("c1") < pl.col("stop")).alias("safe1"),
        pl.when(lg).then(pl.col("c4") > pl.col("stop")).otherwise(pl.col("c4") < pl.col("stop")).alias("safe4"),
        # R of a stop-out at the level vs holding to +4h, in sigma units (positive = the stop-out saved loss)
        pl.when(lg).then((pl.col("stop") / pl.col("c4")).log() / pl.col("sig")).otherwise((pl.col("c4") / pl.col("stop")).log() / pl.col("sig")).alias("r_stop_vs_hold4"),
    )
    return df


def part_of(t_ms: np.ndarray) -> np.ndarray:
    t = np.asarray(t_ms, np.int64)
    p = np.full(len(t), "", dtype=object)
    p[(t >= int(PART_A[0].timestamp() * 1000)) & (t < int(PART_A[1].timestamp() * 1000))] = "A"
    p[t >= int(PART_B0.timestamp() * 1000)] = "B"
    return p


def counts(df: pl.DataFrame) -> dict:
    x = df.filter(pl.col("cls") == "crypto").with_columns(pl.Series("part", part_of(df.filter(pl.col("cls") == "crypto")["t"].to_numpy())))
    out = {}
    for p in ("A", "B"):
        y = x.filter(pl.col("part") == p)
        out[p] = {"units": y.height, "symbols": y["symbol"].n_unique(), "by_ctype": y.group_by("ctype").len().sort("ctype").to_dicts(),
                  "crossing_days": int(y.filter(pl.col("ctype").is_in(["last_only", "both"]))["t_cross"].drop_nulls().cast(pl.Int64).__floordiv__(C.DAY).n_unique()),
                  "t_max": C.iso(int(y["t"].max())) if y.height else None}
    return out


def delta_stats(lo: pl.DataFrame, bo: pl.DataFrame, col: str, B: int = B_BOOT, seed: int = C.SEED) -> dict:
    """Delta = P(col | last_only) - P(col | both) with a day-cluster bootstrap (days of the crossing hour) and the analytic
    (delta-method, day-clustered) companion."""
    dl = (lo["t_cross"] // C.DAY).to_numpy()
    db = (bo["t_cross"] // C.DAY).to_numpy()
    days = np.unique(np.r_[dl, db])
    il, ib = np.searchsorted(days, dl), np.searchsorted(days, db)
    G = len(days)
    nl = np.bincount(il, minlength=G).astype(float)
    sl = np.bincount(il, weights=lo[col].cast(pl.Float64).to_numpy(), minlength=G)
    nb = np.bincount(ib, minlength=G).astype(float)
    sb = np.bincount(ib, weights=bo[col].cast(pl.Float64).to_numpy(), minlength=G)
    p1, p2 = sl.sum() / nl.sum(), sb.sum() / nb.sum()
    delta = p1 - p2
    rng = np.random.default_rng(seed)
    draws = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        a1, a2 = w @ nl, w @ nb
        draws[b] = (w @ sl) / a1 - (w @ sb) / a2 if a1 > 0 and a2 > 0 else np.nan
    e = (sl - p1 * nl) / nl.sum() - (sb - p2 * nb) / nb.sum()
    se = math.sqrt(G / (G - 1) * np.sum(e * e)) if G > 1 else float("nan")
    z = (delta - BAR) / se if se > 0 else float("nan")
    return {"n_last_only": int(nl.sum()), "n_both": int(nb.sum()), "days": int(G), "p_last_only": float(p1), "p_both": float(p2),
            "delta": float(delta), "lb95": float(np.nanquantile(draws, 0.05)), "ub95": float(np.nanquantile(draws, 0.95)),
            "p_reg": C.p_ge_boot(draws, BAR), "p_opp": C.p_le_boot(draws, BAR), "se_analytic": se, "z_analytic": z,
            "p_analytic": C.norm_sf(z) if np.isfinite(z) else None}


def study(df: pl.DataFrame) -> dict:
    res = {}
    for cls in ("crypto", "tradfi"):
        x = df.filter(pl.col("cls") == cls)
        x = x.with_columns(pl.Series("part", part_of(x["t"].to_numpy())))
        res[cls] = {}
        for p in ("A", "B"):
            y = x.filter(pl.col("part") == p)
            lo, bo = y.filter(pl.col("ctype") == "last_only"), y.filter(pl.col("ctype") == "both")
            if lo.height < 30 or bo.height < 30:
                res[cls][p] = {"n_last_only": lo.height, "n_both": bo.height}
                continue
            r = {"plus1h": delta_stats(lo, bo, "safe1"), "plus4h": delta_stats(lo, bo, "safe4"), "h0": delta_stats(lo, bo, "safe0"),
                 "r_stop_vs_hold4_mean": {"last_only": float(lo["r_stop_vs_hold4"].mean()), "both": float(bo["r_stop_vs_hold4"].mean())},
                 "symbols": y["symbol"].n_unique()}
            r["by_k"] = {str(k): {"p_last_only": float(lo.filter(pl.col("k") == k)["safe1"].mean()) if lo.filter(pl.col("k") == k).height else None,
                                  "p_both": float(bo.filter(pl.col("k") == k)["safe1"].mean()) if bo.filter(pl.col("k") == k).height else None}
                         for k in KS}
            res[cls][p] = r
    C.save("res_wick.json", res)
    return res
