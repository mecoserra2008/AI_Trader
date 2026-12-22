"""XBWB arm (a): daily 08:00 UTC BTC print smiles for expiries with 85-240 DTE, IS half-spread buckets, daily traded
amounts. Registered (1124aba): OTM prints in [t - 24 h, t), IV = last_iv, F_i solved from the inverse-option relation,
basis ratio = median F_i / index_i, per-strike medians, raw SVI weighted by sqrt(trades).

    python -m ai_trader.research.xbwb.build_btc
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.xbwb import surface as S

ROOT = Path(__file__).resolve().parents[4]
OPT = ROOT / "data" / "research" / "options"
OPX = ROOT / "data" / "research" / "opx" / "raw" / "opt"
OUT = ROOT / "data" / "research" / "xbwb"
CUT = date(2026, 7, 1)
H_MS = 3_600_000
FIRST, LAST = date(2020, 1, 2), date(2026, 12, 4)
COLS = ["expiry", "strike", "cp", "n", "volume", "last_price", "last_iv", "last_mark", "last_index", "last_ts", "mad_mark", "hour"]


def month_rows(y: int, m: int) -> pl.DataFrame:
    f = OPT / f"btc_{y:04d}-{m:02d}.parquet"
    if not f.exists():
        return pl.DataFrame()
    return pl.read_parquet(f, columns=COLS)


def opx_day(d: date) -> pl.DataFrame:
    f = OPX / f"{d:%Y-%m-%d}.parquet"
    if not f.exists():
        return pl.DataFrame()
    x = pl.read_parquet(f).filter(~pl.col("block") & ~pl.col("combo"))
    if x.height == 0:
        return pl.DataFrame()
    x = x.with_columns(((pl.col("ts") // H_MS) * H_MS).alias("hms"),
                       pl.when(pl.col("cp") > 0).then(pl.lit("C")).otherwise(pl.lit("P")).alias("cps"))
    g = x.sort("ts").group_by("instrument", "hms").agg(
        pl.col("exp_ms").first(), pl.col("K").first().alias("strike"), pl.col("cps").first().alias("cp"),
        pl.len().cast(pl.UInt32).alias("n"), pl.col("amount").sum().alias("volume"), pl.col("price").last().alias("last_price"),
        pl.col("iv").last().alias("last_iv"), pl.col("mark").last().alias("last_mark"), pl.col("index").last().alias("last_index"),
        pl.col("ts").last().alias("last_ts"), (pl.col("price") - pl.col("mark")).abs().median().alias("mad_mark"))
    g = g.with_columns(pl.from_epoch("hms", time_unit="ms").dt.replace_time_zone("UTC").alias("hour"),
                       pl.from_epoch("exp_ms", time_unit="ms").dt.date().alias("expiry"))
    return g.select(COLS)


def solve_forward(price_btc, K, s, T, cp, idx):
    """F with B76(F, K, s, T) / F = price_btc (inverse option). Vectorised bisection on [0.6, 1.8] x index."""
    lo = idx * 0.6
    hi = idx * 1.8
    sgn_hi = np.sign(S.b76(hi, K, s, T, cp) / hi - price_btc)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        g = np.sign(S.b76(mid, K, s, T, cp) / mid - price_btc)
        same = g == sgn_hi
        hi = np.where(same, mid, hi)
        lo = np.where(same, lo, mid)
    F = 0.5 * (lo + hi)
    ok = np.abs(S.b76(F, K, s, T, cp) / F - price_btc) < 0.02 * np.maximum(price_btc, 1e-4) + 2e-5
    return np.where(ok, F, np.nan)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    smiles, vols, hs = [], [], []
    d = FIRST
    cache: dict = {}
    while d <= LAST:
        t_ms = int(datetime(d.year, d.month, d.day, 8, tzinfo=UTC).timestamp() * 1000)
        w0 = t_ms - 24 * H_MS
        parts = []
        need = {(dd.year, dd.month) for dd in (d - timedelta(days=1), d) if dd < date(2026, 11, 14)}
        for key in need:
            if key not in cache:
                mr = month_rows(*key)
                cache[key] = mr.with_columns(pl.col("hour").dt.epoch("ms").alias("hms")) if mr.height else mr
        for key in list(cache):
            if key not in need:
                del cache[key]
        for key in sorted(need):
            c = cache[key]
            if c.height:
                parts.append(c.filter((pl.col("hms") >= w0) & (pl.col("hms") < t_ms)).drop("hms"))
        for dd in (d - timedelta(days=1), d):
            if dd >= date(2026, 11, 14):
                parts.append(opx_day(dd))
        parts = [p for p in parts if p.height]
        if not parts:
            d += timedelta(days=1)
            continue
        x = pl.concat(parts, how="vertical_relaxed")
        del parts
        x = x.with_columns(pl.col("hour").dt.epoch("ms").alias("hms"))
        x = x.filter((pl.col("hms") >= w0) & (pl.col("hms") < t_ms))
        if x.height == 0:
            d += timedelta(days=1)
            continue
        x = x.with_columns(((pl.col("expiry").cast(pl.Datetime("ms")).dt.epoch("ms") + 8 * H_MS - pl.col("hms")) / (365.0 * 24 * H_MS)).alias("T"),
                           ((pl.col("expiry") - pl.lit(d)).dt.total_days()).alias("dte"))
        x = x.filter((pl.col("dte") >= 60) & (pl.col("dte") <= 240) & pl.col("last_iv").is_not_null() & (pl.col("last_iv") > 1))
        if x.height == 0:
            d += timedelta(days=1)
            continue
        K = x["strike"].to_numpy()
        cp = np.where(x["cp"].to_numpy() == "C", 1.0, -1.0)
        s = x["last_iv"].to_numpy() / 100.0
        T = x["T"].to_numpy()
        idx = x["last_index"].to_numpy()
        F = solve_forward(x["last_price"].to_numpy(), K, s, T, cp, idx)
        x = x.with_columns(pl.Series("F", F), pl.Series("ratio", F / idx), pl.Series("k", np.log(K / F)),
                           pl.Series("delta", S.b76_delta(F, K, s, T, cp)))
        # IS half-spread buckets: puts, 60-200 DTE
        if d < CUT:
            p = x.filter((pl.col("cp") == "P") & (pl.col("dte") <= 200) & pl.col("mad_mark").is_not_null() & (pl.col("last_mark") > 0))
            if p.height:
                hs.append(np.c_[np.abs(p["delta"].to_numpy()), (p["mad_mark"] / p["last_mark"]).to_numpy()].astype(np.float32))
        vols.append(x.filter((pl.col("dte") >= 85) & (pl.col("cp") == "P")).group_by("expiry", "strike")
                    .agg(pl.col("volume").sum().cast(pl.Float32)).with_columns(pl.lit(d).alias("day")))
        for e in x.filter(pl.col("dte") >= 85)["expiry"].unique().to_list():
            xe = x.filter((pl.col("expiry") == e) & pl.col("F").is_not_null())
            if xe.height == 0:
                continue
            ratio = float(xe["ratio"].median())
            Te = ((datetime(e.year, e.month, e.day, 8, tzinfo=UTC).timestamp() * 1000) - t_ms) / (365.0 * 24 * H_MS)
            otm = xe.filter(((pl.col("cp") == "P") & (pl.col("k") < 0.02)) | ((pl.col("cp") == "C") & (pl.col("k") > -0.02)))
            g = otm.group_by("strike", "cp").agg(pl.col("last_iv").median().alias("iv"), pl.col("k").median().alias("k"),
                                                 pl.col("n").sum().alias("n")).sort("k")
            fit = None
            if g.height >= 5:
                fit = S.fit_svi(g["k"].to_numpy(), g["iv"].to_numpy() / 100.0, Te, np.sqrt(g["n"].to_numpy().astype(float)))
            row = {"day": d, "expiry": e, "dte": int((e - d).days), "T": Te, "ratio": ratio, "n_strikes": int(g.height),
                   "kmin": float(g["k"].min()) if g.height else None, "kmax": float(g["k"].max()) if g.height else None,
                   "ok": fit is not None}
            if fit is not None:
                row.update({"a": fit["p"][0], "b": fit["p"][1], "rho": fit["p"][2], "m": fit["p"][3], "sig": fit["p"][4],
                            "rmse": fit["rmse"]})
            smiles.append(row)
        d += timedelta(days=1)
        if d.day == 1:
            print(d, len(smiles), flush=True)
    import gc
    cache.clear()
    gc.collect()
    H = np.vstack(hs)
    del hs
    np.save(OUT / "btc_hs_rows.npy", H)
    sm = pl.DataFrame(smiles, infer_schema_length=None)
    sm.write_parquet(OUT / "btc_smiles.parquet")
    pl.concat(vols).write_parquet(OUT / "btc_vol.parquet")
    buckets = [(0.0, 0.08), (0.08, 0.15), (0.15, 0.25), (0.25, 0.40)]
    hb = {}
    for lo, hi in buckets:
        z = H[(H[:, 0] >= lo) & (H[:, 0] < hi), 1]
        z = z[np.isfinite(z)]
        hb[f"{lo}-{hi}"] = {"median_share": float(np.median(z)), "n": int(len(z))}
    (OUT / "btc_half_buckets.json").write_text(json.dumps(hb, indent=1))
    print("done", sm.height, sm["ok"].sum(), hb)


if __name__ == "__main__":
    main()
