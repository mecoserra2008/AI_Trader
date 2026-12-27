"""SVIX signals (H-SVIX-1 / -2): S(D, 07) SVI residuals, the point-in-time qualification and the OPTW2-replica set.

Rows: OPTW2 fv `is` files (BTC to 2026-12-03, ETH to 2026-12-23); later days are built here from the tick files with the
OPTW2 code (hour-07 aggregation as optw2.surface.opx_day_rows, surface.snapshot, surface.fit_expiry warm-started from the
expiry's latest earlier SVI fit, fv.model_iv_svi).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.svix.signals [BTC ETH]
      -> data/research/svix/ext_<coin>_{rows,smiles}.parquet, data/research/svix/signals_<coin>.parquet
Research / paper only; reads data/research/{optw2,deribit_ticks} only.
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optw2 import cost as CO
from ai_trader.research.optw2 import fv as FV
from ai_trader.research.optw2 import surface as SF

ROOT = SF.ROOT
OUT = ROOT / "data" / "research" / "svix"
TICKS = ROOT / "data" / "research" / "deribit_ticks"
T0 = date(2024, 11, 21)                 # first tick day
SIG_END = date(2026, 12, 24)            # last signal day (every exit window inside the tick data)
EXT_END = date(2026, 12, 25)            # extension rows / smiles through this day (D+1 of the last signal day)
LAST_TICK = date(2026, 12, 26)
FV_END = {"BTC": date(2026, 12, 3), "ETH": date(2026, 12, 23)}
CUT = date(2026, 7, 1)
H_MS, DAY_MS = 3_600_000, 86_400_000
SHIFT_MAX = 30
FV_COLS = ["day", "hh", "instrument", "expiry", "strike", "cp", "tau", "F", "iv_mark", "iv_vwap", "vega", "n", "last_mark", "last_index"]


def seg(d: date) -> str:
    return "IS" if d < CUT else "HO"


def ms(d: date, hh: int = 0, sec: float = 0.0) -> int:
    return int(datetime(d.year, d.month, d.day, hh, tzinfo=UTC).timestamp() * 1000 + sec * 1000)


def ticks_day(coin: str, d: date) -> pl.DataFrame:
    """One UTC day of option prints, block and combo excluded (empty frame if the file is missing)."""
    f = TICKS / coin.lower() / f"{d:%Y-%m-%d}.parquet"
    if not f.exists():
        return pl.DataFrame()
    x = pl.read_parquet(f, columns=["ts", "instrument", "exp_ms", "K", "cp", "price", "mark", "iv", "index", "side", "amount", "block", "combo"])
    return x.filter(~pl.col("block") & ~pl.col("combo")).drop("block", "combo").sort("ts")


def hour_rows(x: pl.DataFrame, d: date, hh: int) -> pl.DataFrame:
    """Hour-hh aggregate rows in the optw2.surface COLS layout (as opx_day_rows)."""
    if x.height == 0:
        return pl.DataFrame()
    a, b = ms(d, hh), ms(d, hh) + H_MS
    g = x.filter((pl.col("ts") >= a) & (pl.col("ts") < b))
    if g.height == 0:
        return pl.DataFrame()
    g = g.with_columns(pl.when(pl.col("cp") > 0).then(pl.lit("C")).otherwise(pl.lit("P")).alias("cps")).sort("ts")
    r = g.group_by("instrument").agg(
        pl.col("exp_ms").first(), pl.col("K").first().alias("strike"), pl.col("cps").first().alias("cp"), pl.len().cast(pl.UInt32).alias("n"),
        pl.col("amount").sum().alias("volume"), pl.col("price").last().alias("last_price"),
        ((pl.col("price") * pl.col("amount")).sum() / pl.col("amount").sum()).alias("vwap"), pl.col("iv").last().alias("last_iv"),
        pl.col("mark").last().alias("last_mark"), pl.col("index").last().alias("last_index"), pl.col("ts").last().alias("last_ts"))
    return r.with_columns(pl.lit(datetime(d.year, d.month, d.day, hh, tzinfo=UTC)).cast(pl.Datetime("ms", "UTC")).alias("hour"),
                          pl.from_epoch("exp_ms", time_unit="ms").dt.date().alias("expiry")).select(SF.COLS)


def build_extension(coin: str) -> None:
    """S(D, 07) rows with iv_svi and the hour-07 SVI fits for FV_END + 1 .. EXT_END from the tick files."""
    OUT.mkdir(parents=True, exist_ok=True)
    warm: dict = {}
    for r in SF.load_smiles(coin).filter((pl.col("kind") == "svi") & (pl.col("day") <= FV_END[coin])).iter_rows(named=True):
        warm[r["expiry"]] = (r["s_vmin"], r["s_b"], r["s_rho"], r["s_m"], r["s_s"])
    rows, sms = [], []
    d = FV_END[coin] + timedelta(days=1)
    while d <= EXT_END:
        raw = hour_rows(ticks_day(coin, d), d, 7)
        if raw.height >= 4:
            s = SF.snapshot(raw)
            u = s.filter(pl.col("usable") & (pl.col("tau") * 365 >= 1.0))
            smd = {}
            for (e,), ge in u.group_by(["expiry"]):
                f = SF.fit_expiry(ge, warm.get(e))
                if f is not None:
                    smd[e] = f
                    sms.append({"day": d, "hh": 7, "expiry": e, **f})
                    if f["kind"] == "svi":
                        warm[e] = (f["s_vmin"], f["s_b"], f["s_rho"], f["s_m"], f["s_s"])
            if u.height:
                u = u.with_columns(pl.lit(d).alias("day"), pl.lit(7).alias("hh"))
                rows.append(u.select(FV_COLS).with_columns(pl.Series("iv_svi", FV.model_iv_svi(smd, u))))
        d += timedelta(days=1)
    if rows:
        pl.concat(rows, how="diagonal_relaxed").write_parquet(OUT / f"ext_{coin}_rows.parquet")
        pl.DataFrame(sms, infer_schema_length=None).write_parquet(OUT / f"ext_{coin}_smiles.parquet")
    print(coin, "extension rows", sum(r.height for r in rows), "smiles", len(sms), flush=True)


def smiles(coin: str) -> pl.DataFrame:
    """Hour-07 smiles: OPTW2 through FV_END, the tick extension after."""
    a = SF.load_smiles(coin).filter((pl.col("hh") == 7) & (pl.col("day") <= FV_END[coin]))
    f = OUT / f"ext_{coin}_smiles.parquet"
    if f.exists():
        b = pl.read_parquet(f)
        a = pl.concat([a, b.select(a.columns)], how="vertical_relaxed")
    return a


def all_rows(coin: str, d0: date, d1: date) -> pl.DataFrame:
    fs = sorted((SF.OUT / "fv").glob(f"{coin}_*_is.parquet"))
    a = pl.concat([pl.read_parquet(f, columns=FV_COLS + ["iv_svi"]) for f in fs], how="vertical_relaxed")
    a = a.filter((pl.col("day") >= d0) & (pl.col("day") <= min(d1, FV_END[coin])))
    f = OUT / f"ext_{coin}_rows.parquet"
    if f.exists():
        b = pl.read_parquet(f).filter((pl.col("day") > FV_END[coin]) & (pl.col("day") <= d1))
        a = pl.concat([a, b.select(a.columns)], how="vertical_relaxed")
    return a.unique(["day", "instrument"], keep="first").sort("day", "instrument")


def halves(coin: str, d: pl.DataFrame, mark: str, F: str, K: str, tau: str, iv: str) -> np.ndarray:
    """Rolling-model half-spread (USD) per row, day by day (median index of the day), hour 08 (OPTW2 b56)."""
    out = np.full(d.height, np.nan)
    days = d["day"].to_list()
    idx: dict = {}
    for i, x in enumerate(days):
        idx.setdefault(x, []).append(i)
    mid = (d[mark] * d[F]).to_numpy()
    Kv, Fv, tv, iv_ = (d[c].to_numpy().astype(float) for c in (K, F, tau, iv))
    S = d["last_index"].to_numpy().astype(float)
    for dd, ii in idx.items():
        ii = np.array(ii)
        out[ii] = CO.half_vec(coin, dd, mid[ii], float(np.median(S[ii])), Kv[ii], Fv[ii], np.maximum(tv[ii] * 365, 0.25), iv_[ii], 8)
    return out


def build_signals(coin: str) -> pl.DataFrame:
    """Every S(D, 07) row with a finite SVI IV for D in [T0 - SHIFT_MAX, SIG_END] (+ D+1 joins for the replica set)."""
    d = all_rows(coin, T0 - timedelta(days=SHIFT_MAX + 1), EXT_END)
    d = d.filter(pl.col("iv_svi").is_finite() & pl.col("iv_mark").is_finite() & (pl.col("vega") > 0))
    d = d.with_columns((pl.col("iv_mark") - pl.col("iv_svi")).alias("r"),
                       (pl.col("F") / pl.col("last_index")).log().alias("basis"),
                       (pl.col("expiry").cast(pl.Datetime("ms")).dt.epoch("ms") + 8 * H_MS).alias("exp_ms"))
    d = d.with_columns(pl.Series("h0", halves(coin, d, "last_mark", "F", "strike", "tau", "iv_mark")))
    d = d.with_columns((pl.col("r").abs() * pl.col("vega") / (2 * pl.col("h0"))).alias("z"),
                       (-pl.col("r").sign()).cast(pl.Int8).alias("q"))
    nx = d.select("instrument", (pl.col("day") - pl.duration(days=1)).alias("day"), pl.col("r").alias("r1"), pl.col("last_mark").alias("mk1"),
                  pl.col("F").alias("F1"), pl.col("tau").alias("tau1"), pl.col("iv_mark").alias("iv1"), pl.col("strike").alias("K1"),
                  pl.col("iv_svi").alias("iv_svi1"))
    d = d.join(nx, on=["instrument", "day"], how="left")
    # replica h1 exactly as OPTW2 b56: month beta and median index of day D, D+1 mark / forward / tau / IV
    j = d.filter(pl.col("r1").is_not_null())
    h1 = np.full(j.height, np.nan)
    if j.height:
        jj = j.with_columns((pl.col("tau1")).alias("tau1c"))
        h1 = halves(coin, jj, "mk1", "F1", "K1", "tau1c", "iv1")
    j = j.with_columns(pl.Series("h1", h1)).select("day", "instrument", "h1")
    d = d.join(j, on=["day", "instrument"], how="left")
    d = d.with_columns(((pl.col("r").abs() >= (pl.col("h0") + pl.col("h1")) / pl.col("vega")) & pl.col("h1").is_not_null()).alias("rep"),
                       ((-pl.col("r").sign() * (pl.col("r1") - pl.col("r")) * pl.col("vega") - pl.col("h0") - pl.col("h1"))
                        / pl.col("last_index") * 1e4).alias("model_net_bp"))
    d = d.with_columns(pl.lit(coin).alias("coin"))
    OUT.mkdir(parents=True, exist_ok=True)
    d.write_parquet(OUT / f"signals_{coin}.parquet")
    return d


def load_signals(coin: str) -> pl.DataFrame:
    return pl.read_parquet(OUT / f"signals_{coin}.parquet")


def needed(coin: str, sig: pl.DataFrame | None = None) -> dict[date, set[str]]:
    """Entry-day -> instruments whose entry prints are needed by any variant (PIT z >= 0.75, replica, stale shifts L 5..30)."""
    s = sig if sig is not None else load_signals(coin)
    need: dict[date, set[str]] = {}
    base = s.filter((pl.col("day") >= T0) & (pl.col("day") <= SIG_END) & ((pl.col("z") >= 0.75) | pl.col("rep")))
    for r in base.select("day", "instrument").iter_rows():
        need.setdefault(r[0], set()).add(r[1])
    st = s.filter(pl.col("z") >= 1.0).select("day", "instrument", "exp_ms")
    for d0, ins, e in st.iter_rows():
        for L in range(5, SHIFT_MAX + 1):
            d = d0 + timedelta(days=L)
            if T0 <= d <= SIG_END and e > ms(d, 8, 5):
                need.setdefault(d, set()).add(ins)
    return need


if __name__ == "__main__":
    coins = sys.argv[1:] or ["BTC", "ETH"]
    for c in coins:
        build_extension(c)
        s = build_signals(c)
        w = s.filter((pl.col("day") >= T0) & (pl.col("day") <= SIG_END))
        print(c, "rows", w.height, "PIT k1", w.filter(pl.col("z") >= 1).height, "replica", w.filter(pl.col("rep")).height, flush=True)
