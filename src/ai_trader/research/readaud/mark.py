"""H-MEC-MARK: do mark-price and last-price stops trigger in different hours at desk stop distances?

Live: config/risk.yaml stop_trigger_by MarkPrice on every exchange-side stop. Hour resolution only (lake 1h mark and last
bars from 2026-10-01): a lower bound of minute-level disagreement. Entry at every 1h close (E = last close), stop at
E exp(-+k sigma_1h), sigma_1h = sd of the previous 168 hourly last-price log returns (>= 120 finite), k in {1.5, 2.5, 4}.
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view as swv

from ai_trader.research.readaud import common as C

KS = (1.5, 2.5, 4.0)
HMAX = 72
SIG_W = 168
SIG_MIN = 120
PART_A = (C.utc(2026, 10, 8), C.utc(2026, 11, 15))
PART_B = (C.utc(2026, 11, 15), C.utc(2026, 12, 26))
THR, LB = 0.02, 0.01


def _aligned(sym_last: pl.DataFrame, sym_mark: pl.DataFrame):
    j = sym_last.join(sym_mark, on="event_ts", how="full", suffix="_m", coalesce=True).sort("event_ts")
    t = j["event_ts"].dt.epoch("ms").to_numpy()
    lo_t, hi_t = int(t.min()), int(t.max())
    grid = np.arange(lo_t, hi_t + 1, C.H1, dtype=np.int64)
    idx = ((t - lo_t) // C.H1).astype(int)

    def col(c):
        a = np.full(len(grid), np.nan)
        v = j[c].to_numpy().astype(float)
        a[idx] = v
        return a
    return grid, {k: col(k) for k in ("close", "high", "low", "close_m", "high_m", "low_m")}


def first_cross(path: np.ndarray, stop: np.ndarray, long: bool) -> np.ndarray:
    """First column (1-based) where path crosses stop (low <= stop for long, high >= stop for short); 0 = never."""
    hit = path <= stop[:, None] if long else path >= stop[:, None]
    any_ = hit.any(axis=1)
    return np.where(any_, hit.argmax(axis=1) + 1, 0)


def units(sym: str, last: pl.DataFrame, mark: pl.DataFrame) -> list[dict]:
    grid, a = _aligned(last, mark)
    n = len(grid)
    if n < SIG_W + HMAX + 2:
        return []
    lc = np.log(a["close"])
    r = np.r_[np.nan, np.diff(lc)]
    out = []
    # entry i: sigma from r[i-167..i], path bars i+1..i+72
    R = swv(r, SIG_W)[: n - SIG_W + 1]                      # row q covers r[q .. q+167] -> entry i = q + 167
    ent = np.arange(SIG_W - 1, n)
    fin = np.isfinite(R)
    cnt = fin.sum(axis=1)
    with np.errstate(invalid="ignore"):
        mu = np.where(fin, R, 0).sum(axis=1) / np.maximum(cnt, 1)
        var = (np.where(fin, (R - mu[:, None]) ** 2, 0).sum(axis=1)) / np.maximum(cnt - 1, 1)
    sig = np.where(cnt >= SIG_MIN, np.sqrt(var), np.nan)
    keep = ent + HMAX < n
    ent, sig = ent[keep], sig[keep]
    E = a["close"][ent]
    paths = {k: swv(a[k][1:], HMAX)[ent] for k in ("low", "high", "low_m", "high_m")}   # row for entry i covers bars i+1..i+72
    complete = np.all([np.isfinite(paths[k]).all(axis=1) for k in paths], axis=0) & np.isfinite(sig) & np.isfinite(E) & (sig > 0)
    for k in KS:
        for side in ("long", "short"):
            lg = side == "long"
            stop = E * np.exp((-1 if lg else 1) * k * sig)
            fl = first_cross(paths["low" if lg else "high"], stop, lg)
            fm = first_cross(paths["low_m" if lg else "high_m"], stop, lg)
            m = complete & ((fl > 0) | (fm > 0))
            for i in np.where(m)[0]:
                out.append({"symbol": sym, "t": int(grid[ent[i]]), "k": k, "side": side, "fl": int(fl[i]), "fm": int(fm[i])})
    return out


def build() -> pl.DataFrame:
    types = C.lake_symbol_types()
    last = C.lake_bars("last", None, C.utc(2026, 9, 20))
    mark = C.lake_bars("mark", None, C.utc(2026, 10, 1))
    rows = []
    for (sym,), gm in mark.group_by(["symbol"]):
        gl = last.filter(pl.col("symbol") == sym)
        if gl.height == 0:
            continue
        rows += units(sym, gl.select("event_ts", "close", "high", "low"), gm.select("event_ts", "close", "high", "low"))
    df = pl.DataFrame(rows).with_columns(pl.col("symbol").map_elements(lambda s: "tradfi" if C.is_tradfi(s, types) else "crypto",
                                                                       return_dtype=pl.Utf8).alias("cls"))
    return df.with_columns((pl.col("fl") != pl.col("fm")).alias("dis"))


def study(B: int = 2000) -> dict:
    df = build()
    df.write_parquet(C.OUT / "mark_units.parquet")
    res = {}
    for cls in ("crypto", "tradfi"):
        res[cls] = {}
        for part, (lo, hi) in (("A", PART_A), ("B", PART_B)):
            x = df.filter((pl.col("cls") == cls) & (pl.col("t") >= C.ms(lo)) & (pl.col("t") < C.ms(hi)))
            if x.height == 0:
                continue
            dis = x["dis"].to_numpy().astype(float)
            g = C.day_id(x["t"].to_numpy())
            draws = C.boot_ratio_of_sums(dis, np.ones(len(dis)), g, B=B)
            sh = float(dis.mean())
            res[cls][part] = {"units": x.height, "symbols": x["symbol"].n_unique(), "days": int(len(np.unique(g))), "share": sh,
                              "lb95": float(np.quantile(draws, 0.05)), "ub95": float(np.quantile(draws, 0.95)),
                              "p_reg": C.p_ge(draws, LB), "p_opp": C.p_le(draws, THR),
                              "last_only": int(((x["fm"] == 0) & (x["fl"] > 0)).sum()), "mark_only": int(((x["fl"] == 0) & (x["fm"] > 0)).sum()),
                              "last_earlier": int(((x["fl"] > 0) & (x["fm"] > 0) & (x["fl"] < x["fm"])).sum()),
                              "mark_earlier": int(((x["fl"] > 0) & (x["fm"] > 0) & (x["fm"] < x["fl"])).sum()),
                              "by_k": {str(k): float(x.filter(pl.col("k") == k)["dis"].mean()) for k in KS}}
    C.save("mark.json", res)
    return res


if __name__ == "__main__":
    print(study())
