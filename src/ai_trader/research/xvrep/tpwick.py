"""MEC-TPWICK: take-profits trigger on LastPrice (config/settings.yaml tp_trigger_by LastPrice; stops on MarkPrice). Do
TP-level crossings that last makes and mark does not confirm in the same hour revert more often by the next 1h close than
crossings both prices make?

Units (READAUD MEC-MARK / REPL-2b MEC-WICK geometry, unchanged except the level): entry at every 1h close E (lake 1h last
close), sigma_1h = sd of the previous 168 hourly last log returns (>= 120 finite); stop distance k sigma_1h, k in {1.5, 2.5,
4}; TP at rr x the stop distance on the favourable side, rr in {2, 3} (long TP = E exp(+rr k sigma), short TP = E exp(-rr k
sigma)); path = bars i+1 .. i+72 of last (high / low) and mark (high / low); fl / fm = the first bar (1-based) whose last /
mark extreme reaches the TP (0 = never). Hour resolution (lake 1h bars; mark from 2026-10-01): a lower bound of minute-level
disagreement.

Crossing types: last-only = fl > 0 and (fm = 0 or fm > fl); both = fl > 0 and fm = fl. Outcome back1: the last close of bar
fl + 1 (the first close after the crossing hour's close) is back inside the TP (long: close < TP; short: close > TP).
Descriptive: back4 (bar fl + 4) and back0 (the crossing bar's own close).

stop_side=True puts the level on the adverse side (the stop), which reproduces repl2b.wick.units_ext (checked in the premise).
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view as swv

from ai_trader.research.xvrep import common as C

KS = (1.5, 2.5, 4.0)
RRS = (2.0, 3.0)
LEVELS = tuple((rr, k) for rr in RRS for k in KS)
HMAX = 72
EXTRA = 4
SIG_W = 168
SIG_MIN = 120
AS_OF = C.utc(2026, 12, 29, 9, 0)                 # = repl2b.wick.AS_OF
PART_A = (C.ms(2026, 10, 8), C.ms(2026, 12, 1))   # registered: entry hour in [10-08, 12-01) = Part A; >= 12-01 = Part B
PART_B0 = C.ms(2026, 12, 1)
BAR = 0.10


def units(sym: str, last: pl.DataFrame, mark: pl.DataFrame, levels=LEVELS, stop_side: bool = False) -> pl.DataFrame:
    from ai_trader.research.readaud import mark as M

    grid, a = M._aligned(last, mark)
    n = len(grid)
    if n < SIG_W + HMAX + EXTRA + 2:
        return pl.DataFrame()
    lc = np.log(a["close"])
    r = np.r_[np.nan, np.diff(lc)]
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
    out = []
    for rr, k in levels:
        d = rr * k
        for side in ("long", "short"):
            lg = side == "long"
            below = lg if stop_side else not lg        # the level sits below E (long stop, short TP) or above (long TP, short stop)
            level = E * np.exp((-1 if below else 1) * d * sig)
            fl = M.first_cross(paths["low" if below else "high"], level, below)
            fm = M.first_cross(paths["low_m" if below else "high_m"], level, below)
            ii = np.where(complete & ((fl > 0) | (fm > 0)))[0]
            if not len(ii):
                continue
            j = ent[ii] + fl[ii]
            hit = fl[ii] > 0
            jj = np.where(hit, j, 0)
            nan = np.full(len(ii), np.nan)
            out.append(pl.DataFrame({"symbol": [sym] * len(ii), "t": grid[ent[ii]].astype(np.int64), "rr": np.full(len(ii), rr), "k_stop": np.full(len(ii), k),
                                     "dist": np.full(len(ii), d), "side": [side] * len(ii), "fl": fl[ii].astype(np.int64), "fm": fm[ii].astype(np.int64),
                                     "level": level[ii], "sig": sig[ii], "below": np.full(len(ii), bool(below)),
                                     "t_cross": pl.Series(np.where(hit, grid[jj], 0).astype(np.int64)),
                                     "c0": np.where(hit, cl[jj], nan), "c1": np.where(hit, cl[np.minimum(jj + 1, n - 1)], nan),
                                     "c4": np.where(hit, cl[np.minimum(jj + 4, n - 1)], nan)})
                       .with_columns(pl.when(pl.col("fl") > 0).then(pl.col("t_cross")).otherwise(None).alias("t_cross")))
    return pl.concat(out) if out else pl.DataFrame()


def build(last: pl.DataFrame, mark: pl.DataFrame) -> pl.DataFrame:
    from ai_trader.research.readaud import common as RC

    types = RC.lake_symbol_types(AS_OF)
    rows = []
    for (sym,), gm in mark.group_by(["symbol"]):
        gl = last.filter(pl.col("symbol") == sym)
        if gl.height == 0:
            continue
        u = units(sym, gl.select("event_ts", "close", "high", "low"), gm.select("event_ts", "close", "high", "low"))
        if u.height:
            rows.append(u)
    df = pl.concat(rows)
    df = df.with_columns(pl.col("symbol").map_elements(lambda s: "tradfi" if RC.is_tradfi(s, types) else "crypto", return_dtype=pl.Utf8).alias("cls"))
    inside = {c: pl.when(pl.col("below")).then(pl.col(c) > pl.col("level")).otherwise(pl.col(c) < pl.col("level")) for c in ("c0", "c1", "c4")}
    return df.with_columns(
        pl.when((pl.col("fl") > 0) & ((pl.col("fm") == 0) | (pl.col("fm") > pl.col("fl")))).then(pl.lit("last_only"))
          .when((pl.col("fl") > 0) & (pl.col("fm") == pl.col("fl"))).then(pl.lit("both"))
          .when((pl.col("fm") > 0) & ((pl.col("fl") == 0) | (pl.col("fl") > pl.col("fm")))).then(pl.lit("mark_first"))
          .otherwise(pl.lit("none")).alias("ctype"),
        inside["c0"].alias("back0"), inside["c1"].alias("back1"), inside["c4"].alias("back4"))


def part_of(t_ms: np.ndarray) -> np.ndarray:
    t = np.asarray(t_ms, np.int64)
    p = np.full(len(t), "", dtype=object)
    p[(t >= PART_A[0]) & (t < PART_A[1])] = "A"
    p[t >= PART_B0] = "B"
    return p


def counts(df: pl.DataFrame) -> dict:
    """Unit and crossing-type counts by class and part (no outcome)."""
    out = {}
    for cls in ("crypto", "tradfi"):
        x = df.filter(pl.col("cls") == cls)
        x = x.with_columns(pl.Series("part", part_of(x["t"].to_numpy())))
        for p in ("A", "B"):
            y = x.filter(pl.col("part") == p)
            cr = y.filter(pl.col("ctype").is_in(["last_only", "both"]))
            out[f"{cls}_{p}"] = {"units": y.height, "symbols": y["symbol"].n_unique(), "by_ctype": y.group_by("ctype").len().sort("ctype").to_dicts(),
                                 "crossing_days": int((cr["t_cross"] // C.DAY).n_unique()) if cr.height else 0,
                                 "by_dist_last_only": y.filter(pl.col("ctype") == "last_only").group_by("dist").len().sort("dist").to_dicts(),
                                 "t_max": C.iso(int(y["t"].max())) if y.height else None}
    return out


def study_part(y: pl.DataFrame) -> dict:
    """Delta = P(back1 | last-only) - P(back1 | both), day-cluster bootstrap and the analytic companion (repl2b.wick.delta_stats,
    bar 0.10)."""
    from ai_trader.research.repl2b import wick as W

    lo, bo = y.filter(pl.col("ctype") == "last_only"), y.filter(pl.col("ctype") == "both")
    if lo.height < 30 or bo.height < 30:
        return {"plus1h": None, "n_last_only": lo.height, "n_both": bo.height}
    r = {"plus1h": W.delta_stats(lo, bo, "back1"), "plus4h": W.delta_stats(lo, bo, "back4"), "h0": W.delta_stats(lo, bo, "back0"),
         "symbols": y["symbol"].n_unique()}
    r["by_dist"] = {str(d): {"n_last_only": lo.filter(pl.col("dist") == d).height,
                             "p_last_only": float(lo.filter(pl.col("dist") == d)["back1"].mean()) if lo.filter(pl.col("dist") == d).height else None,
                             "p_both": float(bo.filter(pl.col("dist") == d)["back1"].mean()) if bo.filter(pl.col("dist") == d).height else None}
                    for d in sorted({rr * k for rr, k in LEVELS})}
    return r


def study(df: pl.DataFrame) -> dict:
    res = {}
    for cls in ("crypto", "tradfi"):
        x = df.filter(pl.col("cls") == cls)
        x = x.with_columns(pl.Series("part", part_of(x["t"].to_numpy())))
        res[cls] = {p: study_part(x.filter(pl.col("part") == p)) for p in ("A", "B")}
    C.save("res_tpwick.json", res)
    return res
