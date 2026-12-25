"""OPTW2 surface panel: hourly snapshots of Deribit option marks -> put-call-parity forwards, mark IVs and per-expiry svi_v2
smiles (block OPTW2 COMMON DEFINITIONS).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw2.surface BTC|ETH
      -> data/research/optw2/surface/<coin>/rows_<YYYY-MM>.parquet  (usable rows of the snapshots used: hours 07 and 08 every
                                                                    day, plus hours 23 (prev day), 03, 11, 15, 19 on Fridays)
         data/research/optw2/surface/<coin>/smiles.parquet          (one row per (day, hour, expiry) fit)

Snapshot S(D, H) = rows with hour == H (trades in [H:00, H+1:00)); a surface used at D H:00 is fit on S(D, H-1).
Inputs are read-only (data/research/options, options_eth, opx/raw/opt). Research / paper only; no network.
"""

from __future__ import annotations

import math
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import opx_surface as X

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "optw2"
OPT = {"BTC": ROOT / "data" / "research" / "options", "ETH": ROOT / "data" / "research" / "options_eth"}
OPX_RAW = ROOT / "data" / "research" / "opx" / "raw" / "opt"
H_MS, DAY_MS = 3_600_000, 86_400_000
YEAR = 365.0
DAILY_HOURS = (7, 8)
FRIDAY_EXTRA = (3, 11, 15, 19, 23)            # 23 = the Thursday hour feeding the Friday 00:00 surface
FIRST = {"BTC": date(2020, 1, 1), "ETH": date(2024, 11, 21)}
LAST = {"BTC": date(2026, 12, 4), "ETH": date(2026, 12, 23)}
BTC_HOURLY_END = date(2026, 11, 13)
COLS = ["instrument", "expiry", "strike", "cp", "n", "volume", "last_price", "vwap", "last_iv", "last_mark", "last_index",
        "last_ts", "hour"]


def segment(d: date) -> str:
    return "llm_in_sample" if d < date(2026, 7, 1) else "clean_holdout"


def _guard(p: Path) -> None:
    s = str(p.resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s or "/opx/raw" in s:
        raise PermissionError(f"refusing to write {p}")


# ====================================================================== loading
def opx_day_rows(d: date) -> pl.DataFrame:
    """All hours of one day from the OPX every-print files, aggregated like options_download (block / combo excluded)."""
    f = OPX_RAW / f"{d:%Y-%m-%d}.parquet"
    if not f.exists():
        return pl.DataFrame()
    x = pl.read_parquet(f).filter(~pl.col("block") & ~pl.col("combo")).sort("ts")
    if x.height == 0:
        return pl.DataFrame()
    x = x.with_columns(((pl.col("ts") // H_MS) * H_MS).alias("hms"),
                       pl.when(pl.col("cp") > 0).then(pl.lit("C")).otherwise(pl.lit("P")).alias("cps"))
    g = x.group_by("instrument", "hms").agg(
        pl.col("exp_ms").first(), pl.col("K").first().alias("strike"), pl.col("cps").first().alias("cp"),
        pl.len().cast(pl.UInt32).alias("n"), pl.col("amount").sum().alias("volume"), pl.col("price").last().alias("last_price"),
        ((pl.col("price") * pl.col("amount")).sum() / pl.col("amount").sum()).alias("vwap"), pl.col("iv").last().alias("last_iv"),
        pl.col("mark").last().alias("last_mark"), pl.col("index").last().alias("last_index"), pl.col("ts").last().alias("last_ts"))
    return g.with_columns(pl.from_epoch("hms", time_unit="ms").dt.replace_time_zone("UTC").alias("hour"),
                          pl.from_epoch("exp_ms", time_unit="ms").dt.date().alias("expiry")).select(COLS)


def month_rows(coin: str, y: int, m: int) -> pl.DataFrame:
    """Raw hourly aggregates of a month (BTC after 2026-11-13 from the OPX every-print files)."""
    f = OPT[coin] / f"{coin.lower()}_{y:04d}-{m:02d}.parquet"
    parts = []
    if f.exists():
        parts.append(pl.read_parquet(f, columns=COLS))
    if coin == "BTC" and (y, m) >= (2026, 11):
        d = date(y, m, 1)
        while d.month == m and d <= LAST["BTC"]:
            if d > BTC_HOURLY_END:
                r = opx_day_rows(d)
                if r.height:
                    parts.append(r.with_columns(pl.col("n").cast(pl.UInt32)))
            d += timedelta(days=1)
    if not parts:
        return pl.DataFrame()
    return pl.concat([p.select(COLS).with_columns(pl.col("n").cast(pl.UInt32), pl.col("hour").cast(pl.Datetime("ms", "UTC")),
                                                  pl.col("last_ts").cast(pl.Int64)) for p in parts])


def wanted_hours(d: date) -> tuple[int, ...]:
    hs = list(DAILY_HOURS)
    if d.weekday() == 4:
        hs += [3, 11, 15, 19]
    if d.weekday() == 3:
        hs += [23]
    return tuple(hs)


# ====================================================================== forward, IV
def parity_basis(g: pl.DataFrame) -> float:
    """Median ln(F_K / S_pair) over strikes with both a call and a put mark and |ln K / S| <= 0.10; nan if none."""
    c = g.filter(pl.col("cp") == "C").select("strike", pl.col("last_mark").alias("c"), pl.col("last_index").alias("sc"))
    p = g.filter(pl.col("cp") == "P").select("strike", pl.col("last_mark").alias("p"), pl.col("last_index").alias("sp"))
    j = c.join(p, on="strike")
    if j.height == 0:
        return float("nan")
    K = j["strike"].to_numpy()
    den = 1.0 - (j["c"].to_numpy() - j["p"].to_numpy())
    S = 0.5 * (j["sc"].to_numpy() + j["sp"].to_numpy())
    with np.errstate(divide="ignore", invalid="ignore"):
        F = np.where(den > 0.05, K / den, np.nan)
        b = np.log(F / S)
    ok = np.isfinite(b) & (np.abs(np.log(K / S)) <= 0.10) & (np.abs(b) < 0.25)
    return float(np.median(b[ok])) if ok.any() else float("nan")


def snapshot(raw: pl.DataFrame) -> pl.DataFrame:
    """One hour's raw rows (several expiries) -> rows with tau, F (parity basis), mark / vwap IV, delta, usable flag, and
    the trade-IV-implied forward for validation."""
    if raw.height == 0:
        return raw
    raw = raw.filter(pl.col("last_mark").is_not_null() & pl.col("last_index").is_not_null() & (pl.col("last_mark") > 0))
    exp_ms = raw["expiry"].cast(pl.Datetime("ms")).dt.epoch("ms").to_numpy() + 8 * H_MS
    tau = (exp_ms - raw["last_ts"].to_numpy()) / (DAY_MS * YEAR)
    raw = raw.with_columns(pl.Series("tau", tau))
    raw = raw.filter(pl.col("tau") > 0.5 / YEAR)
    bas = {}
    for (e,), g in raw.group_by(["expiry"]):
        bas[e] = (parity_basis(g), float(g["tau"].median()))
    have = [(t, b / t) for b, t in bas.values() if np.isfinite(b)]
    hv = sorted(have)
    out_b = {}
    for e, (b, t) in bas.items():
        if np.isfinite(b):
            out_b[e] = (b, "parity")
        elif hv:
            ts, rs = np.array([x[0] for x in hv]), np.array([x[1] for x in hv])
            out_b[e] = (float(np.interp(t, ts, rs) * t), "interp")
        else:
            out_b[e] = (0.0, "zero")
    raw = raw.with_columns(pl.col("expiry").replace_strict({k: v[0] for k, v in out_b.items()}, return_dtype=pl.Float64).alias("basis"),
                           pl.col("expiry").replace_strict({k: v[1] for k, v in out_b.items()}, return_dtype=pl.String).alias("bsrc"))
    S = raw["last_index"].to_numpy().astype(float)
    F = S * np.exp(raw["basis"].to_numpy())
    K = raw["strike"].to_numpy().astype(float)
    cpn = np.where(raw["cp"].to_numpy() == "C", 1.0, -1.0)
    tau = raw["tau"].to_numpy()
    iv_m = X.implied_vol(raw["last_mark"].to_numpy() * F, F, K, tau, cpn)
    vw = raw["vwap"].fill_null(float("nan")).to_numpy().astype(float)
    iv_v = X.implied_vol(vw * F, F, K, tau, cpn)
    lp = raw["last_price"].fill_null(float("nan")).to_numpy().astype(float)
    liv = raw["last_iv"].fill_null(float("nan")).to_numpy().astype(float) / 100.0
    with np.errstate(all="ignore"):
        Ft = X.forward_from_inverse_trade(lp, liv, K, tau, cpn, S)
        _, dl, _, vg = X.b76(F, K, tau, np.where(np.isfinite(iv_m), iv_m, 0.5), cpn)
    otm = np.where(cpn > 0, K >= F, K < F)
    usable = otm & (tau * YEAR >= 1.0) & (tau * YEAR <= 180.0) & np.isfinite(iv_m) & (iv_m >= 0.05) & (iv_m <= 5.0) & (np.abs(dl) >= 0.03)
    return raw.with_columns(pl.Series("F", F), pl.Series("iv_mark", iv_m), pl.Series("iv_vwap", iv_v), pl.Series("F_trade", Ft),
                            pl.Series("delta", dl), pl.Series("vega", vg), pl.Series("usable", usable))


# ====================================================================== smiles
def fit_expiry(g: pl.DataFrame, warm: tuple | None = None) -> dict | None:
    """svi_v2 smile of one expiry from its usable rows; x = ln(K / F) / sqrt(tau_e) with tau_e the median row tau. warm: the
    expiry's previous svi parameters (the folder fit tries them first and falls back to its 6 starts)."""
    tau_e = float(g["tau"].median())
    x = np.log(g["strike"].to_numpy() / g["F"].to_numpy()) / math.sqrt(tau_e)
    o = np.argsort(x)
    sm = X.fit_smile(x[o], g["iv_mark"].to_numpy()[o], g["n"].to_numpy().astype(float)[o], tau_e, warm=warm)
    if sm is None:
        return None
    sv = sm.svi or (float("nan"),) * 5
    return {"tau": tau_e, "kind": sm.kind, "qa": sm.a, "qb": sm.b, "qc": sm.c, "x_lo": sm.x_lo, "x_hi": sm.x_hi,
            "s_vmin": sv[0], "s_b": sv[1], "s_rho": sv[2], "s_m": sv[3], "s_s": sv[4], "rmse": sm.rmse, "n_strikes": sm.n_strikes,
            "basis": float(g["basis"][0]), "bsrc": g["bsrc"][0], "S": float(g["last_index"].median())}


def smile_obj(r: dict) -> X.Smile:
    svi = None if r["kind"] != "svi" else (r["s_vmin"], r["s_b"], r["s_rho"], r["s_m"], r["s_s"])
    return X.Smile(r["tau"], r["qa"], r["qb"], r["qc"], r["x_lo"], r["x_hi"], r["kind"], svi, r["rmse"], r["n_strikes"])


def smile_iv(r: dict, k: np.ndarray | float) -> np.ndarray:
    """IV at log-moneyness k = ln(K / F) (sticky moneyness: the smile's x = k / sqrt(tau_e))."""
    return smile_obj(r).sig_x(np.asarray(k, float) / math.sqrt(r["tau"]))


FIT_HOURS = (7, 3, 11, 15, 19, 23)        # hour 08 rows are out-of-sample targets only (not fit)


def build(coin: str, m0: str | None = None, m1: str | None = None) -> None:
    """Month by month (optionally months m0 .. m1, 'YYYY-MM'), resumable (a month is skipped when both of its files exist)."""
    od = OUT / "surface" / coin
    od.mkdir(parents=True, exist_ok=True)
    _guard(od)
    warm: dict = {}
    d0, d1 = FIRST[coin], LAST[coin]
    if m0:
        d0 = max(d0, date(int(m0[:4]), int(m0[5:7]), 1))
    if m1:
        d1 = min(d1, date(int(m1[:4]), int(m1[5:7]), 28))
    y, m = d0.year, d0.month
    while (y, m) <= (d1.year, d1.month):
        fo, fs = od / f"rows_{y:04d}-{m:02d}.parquet", od / f"smiles_{y:04d}-{m:02d}.parquet"
        if fo.exists() and fs.exists():
            for r in pl.read_parquet(fs).filter(pl.col("kind") == "svi").iter_rows(named=True):
                warm[r["expiry"]] = (r["s_vmin"], r["s_b"], r["s_rho"], r["s_m"], r["s_s"])
        else:
            raw = month_rows(coin, y, m)
            parts, sm_rows = [], []
            if raw.height:
                raw = raw.with_columns(pl.col("hour").dt.date().alias("day"), pl.col("hour").dt.hour().alias("hh"))
                for dd in sorted(raw["day"].unique().to_list()):
                    gd = raw.filter(pl.col("day") == dd)
                    for hh in sorted(wanted_hours(dd)):
                        g = gd.filter(pl.col("hh") == hh)
                        if g.height < 4:
                            continue
                        s = snapshot(g.drop("day", "hh"))
                        if s.height == 0:
                            continue
                        s = s.with_columns(pl.lit(dd).alias("day"), pl.lit(hh).alias("hh"))
                        parts.append(s)
                        if hh not in FIT_HOURS:
                            continue
                        u = s.filter(pl.col("usable"))
                        for (e,), ge in u.group_by(["expiry"]):
                            f = fit_expiry(ge, warm.get(e))
                            if f is not None:
                                sm_rows.append({"day": dd, "hh": hh, "expiry": e, **f})
                                if f["kind"] == "svi":
                                    warm[e] = (f["s_vmin"], f["s_b"], f["s_rho"], f["s_m"], f["s_s"])
            if parts:
                pl.concat(parts, how="diagonal_relaxed").write_parquet(fo, compression="zstd")
                pl.DataFrame(sm_rows, infer_schema_length=None).write_parquet(fs, compression="zstd")
                print(f"{coin} {y}-{m:02d}: {sum(p.height for p in parts)} rows, {len(sm_rows)} smiles", flush=True)
        m += 1
        if m == 13:
            y, m = y + 1, 1
    print("done", coin)


def load_rows(coin: str, hours: tuple[int, ...] | None = None, usable_only: bool = True, columns: list[str] | None = None,
              d0: date | None = None, d1: date | None = None) -> pl.DataFrame:
    od = OUT / "surface" / coin
    fs = sorted(od.glob("rows_*.parquet"))
    if d0 is not None or d1 is not None:
        lo = f"rows_{d0:%Y-%m}" if d0 else ""
        hi = f"rows_{d1:%Y-%m}" if d1 else "z"
        fs = [f for f in fs if lo <= f.stem <= hi]
    q = pl.scan_parquet([str(f) for f in fs])
    if d0 is not None:
        q = q.filter(pl.col("day") >= d0)
    if d1 is not None:
        q = q.filter(pl.col("day") <= d1)
    if usable_only:
        q = q.filter(pl.col("usable"))
    if hours is not None:
        q = q.filter(pl.col("hh").is_in(list(hours)))
    if columns:
        q = q.select(columns)
    return q.collect()


def load_smiles(coin: str) -> pl.DataFrame:
    return pl.read_parquet(str(OUT / "surface" / coin / "smiles_*.parquet")).sort("day", "hh", "expiry")


if __name__ == "__main__":
    a = sys.argv[1:]
    build(a[0], a[1] if len(a) > 1 else None, a[2] if len(a) > 2 else None)
    _ = datetime.now(UTC)
