"""FUNDTOT data: the Bybit allperp panel (FUNDDECAY's stored eligible extremes, checked against the allperp manifest and
rebuilt from raw for named symbols), the Binance panel (REPL-2b's stored READAUD origins on Binance USDT-M funding after the
filler rule, rebuilt from raw for named symbols), FUNDDECAY's Deribit rows, V1CCOST's per-trade funding and the later read's
lake / allperp panel.

Every panel row is a 00:00 UTC settlement with a full 90-day history (readaud.fread.origins) whose last print is in its
trailing-90-day top or bottom decile by fread's mid-rank pct (ties count one half: the tie rule D-BNFUND21-QA checks).
Eligible: last != 0, no interval switch in [t - 7 d, t + 7 d], every expected settlement in (t, t + 7 d] and (t, t + 24 h]
present (fread.eligible plus H-AUD-DECAY's 24 h count, as FUNDDECAY). E085 = s x decay_sum(last, mu, iv, 24, 0.85), known at t.
D(0.85) = eligible with E085 > 0 (H-AUD-DECAY's population).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C

FD = C.ROOT / "data" / "research" / "funddecay"
BN_ORIGINS = C.ROOT / "data" / "research" / "repl2b" / "fread_bn_origins.parquet"
ER_FUND = C.ROOT / "data" / "research" / "v1ccost" / "er_fund.parquet"
ERFC_TABLE = C.ROOT / "data" / "research" / "trendcost" / "erfc_table.parquet"
REALISED = ("real24", "real7", "decay7")
# Binance USDT-M symbols that are not crypto (metals / equities); excluded like FUNDDECAY's TradFi perps (premise lists them)
BN_TRADFI_PREFIX = ("XAU", "XAG", "PAXG", "XPT", "XPD", "TSLA", "NVDA", "AAPL", "MSTR", "COIN", "HOOD", "AMZN", "GOOGL", "META", "MSFT", "SPY", "QQQ")


def with_e085(df: pl.DataFrame, mu_col: str = "mean_90") -> pl.DataFrame:
    if df.height == 0:
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias("E085"))
    last, mu, iv = (df[c].to_numpy() for c in ("last", mu_col, "interval_h"))
    return df.with_columns(pl.Series("E085", C.cost(last, mu, iv, 24.0, C.PHI_DESK)))


def eligible24(df: pl.DataFrame) -> pl.DataFrame:
    """fread.eligible plus the 24 h count (H-AUD-DECAY / FUNDDECAY)."""
    from ai_trader.research.readaud import fread as F

    x = F.eligible(df)
    iv = x["interval_h"].to_numpy()
    n24 = np.array([round(24 / v) if v > 0 else -1 for v in iv], dtype=float)
    return x.filter(pl.Series(x["n24_act"].to_numpy() == n24))


# ---------------------------------------------------------------------------------------------- Bybit (fit venue)
def bybit(realised: bool = True) -> pl.DataFrame:
    """FUNDDECAY's eligible crypto extremes (IS 2025-03-01 .. 2026-06-24, HO 2026-07-01 .. 12-21) with E085."""
    df = pl.read_parquet(FD / "eligible.parquet").filter(pl.col("kind") == "crypto")
    if not realised:
        df = df.drop([c for c in REALISED if c in df.columns])
    return df


def bybit_rebuild(symbols: list[str]) -> pl.DataFrame:
    """FUNDDECAY's construction from the raw allperp files for named symbols (funddecay.data.panel / eligible / with_s)."""
    from ai_trader.research.funddecay import data as FDD

    P, _ = FDD.panel(realised=True, symbols=symbols)
    return FDD.with_s(FDD.eligible(P))


# ---------------------------------------------------------------------------------------------- Binance (verdict venue)
def bn_segment(t) -> np.ndarray:
    t = np.asarray(t, np.int64)
    out = np.full(len(t), "", dtype=object)
    for nm, (a, b) in (("EARLY", C.BN_EARLY), ("MID", C.BN_MID), ("HO", C.BN_HO)):
        out[(t >= a) & (t <= b)] = nm
    return out


def bn_tradfi(sym: str) -> bool:
    return sym.startswith(BN_TRADFI_PREFIX)


def binance_all(realised: bool = True) -> pl.DataFrame:
    """REPL-2b's stored origins (every 00:00 origin, extremes and not) with FUNDTOT's segments."""
    df = pl.read_parquet(BN_ORIGINS)
    if not realised:
        df = df.drop([c for c in REALISED if c in df.columns])
    df = df.rename({"seg": "seg_repl2b"})
    return df.with_columns(pl.Series("seg", bn_segment(df["t"].to_numpy())).cast(pl.String),
                           pl.Series("tradfi", [bn_tradfi(s) for s in df["symbol"].to_list()]))


def binance(realised: bool = True) -> pl.DataFrame:
    """Eligible decile extremes in a FUNDTOT segment, crypto only, with E085 (D(0.85) = E085 > 0)."""
    from ai_trader.research.readaud import fread as F

    df = binance_all(realised)
    df = df.filter((pl.col("seg") != "") & ~pl.col("tradfi") & ((pl.col("pct") >= F.DECILE_HI) | (pl.col("pct") <= F.DECILE_LO)))
    return with_e085(eligible24(df))


def filler_infos(symbols: list[str]) -> dict[str, dict]:
    """repl2b.premise.filler_infos()'s cached infos for named symbols only (the cache's minute runs filtered on read, so the
    full 20 M-row runs table is never loaded; same values: meta from filler_meta.json, run minutes sorted)."""
    import json

    R2 = C.ROOT / "data" / "research" / "repl2b"
    meta = json.loads((R2 / "filler_meta.json").read_text(encoding="utf-8"))
    runs = pl.scan_parquet(R2 / "filler_runs.parquet").filter(pl.col("symbol").is_in(symbols)).collect()
    g = {s: np.sort(x["minute"].to_numpy()) for (s,), x in runs.group_by(["symbol"])}
    return {s: {**meta[s], "run_minutes": g.get(s, np.array([], np.int64))} for s in symbols if s in meta}


def binance_rebuild(symbols: list[str]) -> pl.DataFrame:
    """REPL-2b's rows rebuilt from the raw Binance funding files with the filler rule (repl2b.freadbn.series with the cached
    filler infos, readaud.fread.origins / origin_features, repl2b.freadbn.segment_of)."""
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.repl2b import freadbn as FB

    infos = filler_infos(symbols)
    rows = []
    for sym in symbols:
        ts, r, _ = FB.series(sym, infos.get(sym))
        o = F.origins(ts)
        seg = FB.segment_of(ts[o])
        keep = seg != ""
        o, seg = o[keep], seg[keep]
        f = F.origin_features(ts, r, o, realised=True)
        d = {"symbol": [sym] * len(o), "t": ts[o], "seg": list(seg)}
        d.update(f)
        rows.append(pl.DataFrame(d))
    return pl.concat(rows, how="vertical_relaxed")


def binance_raw(sym: str, infos: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    from ai_trader.research.repl2b import freadbn as FB

    info = (infos or filler_infos([sym])).get(sym)
    ts, r, _ = FB.series(sym, info)
    return ts, r


# ---------------------------------------------------------------------------------------------- Deribit (arm)
def deribit() -> pl.DataFrame:
    """FUNDDECAY's H-AUD-DECAY rows on DBTFUND's F8 (dbt_rows.parquet), deskaud2.decay.eligible, mu renamed mean_90."""
    from ai_trader.research.deskaud2 import decay as DD

    return with_e085(DD.eligible(pl.read_parquet(FD / "dbt_rows.parquet")).rename({"mu": "mean_90"}))


# ---------------------------------------------------------------------------------------------- trend trades (OSA-ERFUND-ROLL)
def er_fund() -> pl.DataFrame:
    return pl.read_parquet(ER_FUND)


def roll_table(df: pl.DataFrame | None = None) -> pl.DataFrame:
    """er_fund with roll (same-side mean F_R of trades closed in (entry - 365 d, entry], both specs) and flat (same-side mean
    of every trade closed <= entry: the expanding full-history mean), each with its count (nan below 30), and the segment."""
    x = er_fund() if df is None else df
    side, en, ex, F = (x[c].to_numpy() for c in ("side", "entry_ms", "exit_ms", "F_R"))
    roll, nr = C.side_windows(side, en, ex, F, C.ROLL_DAYS)
    flat, nf = C.side_windows(side, en, ex, F, None)
    e = en.astype(np.int64)
    seg = np.where((e >= C.ERA1[0]) & (e < C.ERA1[1]), "ERA1", np.where((e >= C.ERA2[0]) & (e < C.ERA2[1]), "ERA2",
                   np.where((e >= C.HO_R[0]) & (e < C.HO_R[1]), "HO", "")))
    return x.with_columns(pl.Series("roll", roll), pl.Series("n_roll", nr), pl.Series("flat", flat), pl.Series("n_flat", nf),
                          pl.Series("rseg", seg).cast(pl.String))


# ---------------------------------------------------------------------------------------------- later read (lake / allperp)
def later_panel(as_of, origins: tuple[int, int], allow_allperp: bool = True) -> tuple[pl.DataFrame, dict]:
    """OSA-FPHI-TOTAL-L's panel: the allperp files (crypto, prints < as_of) if >= 300 crypto perps reach the last outcome
    day, else Bybit lake funding (funddecay.data.lake_series, prints from LAKE_FROM); FUNDDECAY's construction
    (funddecay.data.panel_from_series: READAUD origins / features, decile extremes, timestamp eligibility), eligible with the
    24 h count, E085; plus coverage counts."""
    from ai_trader.research.funddecay import data as FDD

    a, b = origins
    end = b + 7 * C.DAY

    def seg_fn(t):
        t = np.asarray(t, np.int64)
        return np.where((t >= a) & (t <= b), "L", "")

    info: dict = {}
    src = "lake"
    if allow_allperp:
        ser, ai = FDD.allperp_map(int(as_of.timestamp() * 1000), end)
        info["allperp"] = ai
        if ai["reaching"] >= C.MIN_ALLPERP_L:
            src = "allperp"
    if src == "lake":
        ser, li = FDD.lake_series(as_of, C.LAKE_FROM)
        info["lake"] = li
        last = {s: int(v[0][-1]) for s, v in ser.items() if len(v[0])}
        in_june = [s for s, v in last.items() if v >= C.ms(2027, 6, 1)]
        info["lake"] |= {"symbols_with_june_prints": len(in_june), "reaching_end": sum(last[s] >= end for s in in_june)}
    P = FDD.panel_from_series(ser, seg_fn, realised=True)
    info["source"] = src
    if P.height == 0:
        return P, info
    E = FDD.eligible(P)
    return with_e085(E), info
