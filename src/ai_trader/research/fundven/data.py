"""FUNDVEN data: FUNDTOT's D(0.85) panels per venue (Bybit allperp extremes 2025-03 ..; Binance READAUD origins 2021-04 ..), the
row arrays the table needs, and the later reads' panels (Bybit: fundtot.data.later_panel; Binance: the relx archive plus the
REST top-up, REPL-2b's filler rule and READAUD's construction).

D(0.85) = eligible decile extremes with E085 = s x decay_sum(last, mu_90, interval, 24 h, 0.85) > 0 (H-AUD-DECAY's population,
FUNDTOT's verdict population). num = s x real24 (realised payer funding over (t, t + 24 h]); cost = E085.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C

COLS = ("symbol", "t", "last", "mean_90", "interval_h", "real24", "real7", "E085", "pct")
BNF_REST = C.ROOT / "data" / "research" / "relx" / "binance_funding_rest"


def venue_rows(venue: str, realised: bool = True) -> pl.DataFrame:
    """FUNDTOT's D(0.85) rows of one venue (all segments), with E168 = s x decay_sum(168 h, 0.85) for the 7-day arm."""
    from ai_trader.research.fundtot import data as FD

    df = FD.bybit(realised) if venue == "by" else FD.binance(realised)
    df = df.filter(pl.col("E085") > 0)
    keep = [c for c in COLS if c in df.columns] + ["seg"]
    df = df.select(keep).sort(["t", "symbol"])
    return with_e168(df)


def with_e168(df: pl.DataFrame) -> pl.DataFrame:
    from ai_trader.research.fundtot import common as FC

    if df.height == 0:
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias("E168"))
    last, mu, iv = (df[c].to_numpy() for c in ("last", "mean_90", "interval_h"))
    return df.with_columns(pl.Series("E168", FC.cost(last, mu, iv, 168.0, C.PHI_DESK)))


def arrays(df: pl.DataFrame, horizon: str = "24h", phi: float | None = None) -> dict:
    """Row arrays for table_rows: t, symbol, side, interval, num (s x realised) and cost (E085 / E168, or E(phi) at a constant)."""
    from ai_trader.research.fundtot import common as FC

    last = df["last"].to_numpy()
    s = np.sign(last)
    if horizon == "24h":
        num = s * df["real24"].to_numpy() if "real24" in df.columns else None
        cost = df["E085"].to_numpy() if phi is None else FC.cost(last, df["mean_90"].to_numpy(), df["interval_h"].to_numpy(), 24.0, phi)
    else:
        num = s * df["real7"].to_numpy() if "real7" in df.columns else None
        cost = df["E168"].to_numpy() if phi is None else FC.cost(last, df["mean_90"].to_numpy(), df["interval_h"].to_numpy(), 168.0, phi)
    return {"t": df["t"].to_numpy().astype(np.int64), "sym": df["symbol"].to_numpy(), "side": s, "iv": df["interval_h"].to_numpy().astype(float),
            "num": num, "cost": cost}


def segment_table(df: pl.DataFrame, mlist, horizon: str = "24h", window_d: int = C.WINDOW_D, num_override=None) -> dict:
    a = arrays(df, horizon)
    num = a["num"] if num_override is None else num_override
    lag = C.DAY if horizon == "24h" else 7 * C.DAY
    return C.table_rows(a["t"], a["sym"], a["side"], a["iv"], num, a["cost"], mlist, window_d=window_d, lag_ms=lag)


# ---------------------------------------------------------------------------------------------- later reads
def bybit_later(lo: int = C.L_TABLE_FROM, hi: int = C.L_ORIGINS[1]) -> tuple[pl.DataFrame, dict]:
    """Bybit D(0.85) rows for origins [lo, hi] from fundtot.data.later_panel (allperp files if refreshed so that >= 300 crypto perps
    reach the last outcome day, else Bybit lake funding from 2026-09-01), with E168."""
    from ai_trader.research.fundtot import data as FD

    E, info = FD.later_panel(C.L_AS_OF, (lo, hi))
    if E.height == 0:
        return E, info
    X = E.filter(pl.col("E085") > 0)
    keep = [c for c in COLS if c in X.columns]
    return with_e168(X.select(keep).sort(["t", "symbol"])), info


def bn_series(sym: str, infos: dict, cut_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """Binance funding prints: the relx monthly archive plus the REST top-up (rows after the archive's last ts), prints < cut_ms,
    then REPL-2b's filler rule with the cached kline infos (repl2b.freadbn.series' rule; prints without kline cover are kept)."""
    from ai_trader.research.repl2b import common as RC

    parts = []
    fa = RC.BNF / f"{sym}.parquet"
    if fa.is_file():
        parts.append(pl.read_parquet(fa, columns=["ts", "rate"]))
    fr = BNF_REST / f"{sym}.parquet"
    if fr.is_file():
        r = pl.read_parquet(fr, columns=["ts", "rate"])
        if parts and parts[0].height:
            r = r.filter(pl.col("ts") > parts[0]["ts"].max())
        parts.append(r)
    if not parts:
        return np.array([], np.int64), np.array([], float)
    d = pl.concat(parts).filter(pl.col("ts") < cut_ms).sort("ts").unique("ts", keep="last", maintain_order=True)
    ts, rate = d["ts"].to_numpy().astype(np.int64), d["rate"].to_numpy().astype(float)
    info = infos.get(sym)
    if info is not None and info.get("rows"):
        m = ts // RC.MIN
        run = np.isin(m, info["run_minutes"])
        tail = (m >= info["dead_from"]) if info.get("dead_from") is not None else np.zeros(len(ts), bool)
        keep = ~(run | tail)
        ts, rate = ts[keep], rate[keep]
    return ts, rate


def binance_later(lo: int = C.L_ORIGINS[0], hi: int = C.L_ORIGINS[1], cut_ms: int = C.L_READ) -> tuple[pl.DataFrame, dict]:
    """OSA-FPHI-BN-L's rows: every Binance symbol in the archive (TradFi prefixes out), READAUD origins / features (realised), 00:00
    origins in [lo, hi], decile extremes, eligible with the 24 h count (fundtot.data.eligible24), E085 > 0; coverage = the symbols
    with a print in 2026-11 and how many of them reach 2027-06-30 00:00."""
    from ai_trader.research.fundtot import data as FD
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.repl2b import common as RC

    syms = sorted(p.stem for p in RC.BNF.glob("*.parquet"))
    infos = FD.filler_infos(syms)
    rows, nov, reach = [], 0, 0
    end = C.ms(2027, 6, 30)
    for sym in syms:
        if FD.bn_tradfi(sym):
            continue
        ts, r = bn_series(sym, infos, cut_ms)
        if not len(ts):
            continue
        if ((ts >= C.ms(2026, 11, 1)) & (ts < C.ms(2026, 12, 1))).any():
            nov += 1
            reach += int(ts[-1] >= end)
        o = F.origins(ts)
        o = o[(ts[o] >= lo) & (ts[o] <= hi)]
        if not len(o):
            continue
        f = F.origin_features(ts, r, o, realised=True)
        d = {"symbol": [sym] * len(o), "t": ts[o]}
        d.update(f)
        rows.append(pl.DataFrame(d))
    info = {"symbols_with_nov_prints": nov, "reaching_end": reach, "run": bool(nov > 0 and reach >= C.BN_REACH * nov)}
    if not rows:
        return pl.DataFrame(), info
    df = pl.concat(rows, how="vertical_relaxed")
    df = df.filter((pl.col("pct") >= F.DECILE_HI) | (pl.col("pct") <= F.DECILE_LO))
    E = FD.with_e085(FD.eligible24(df)).filter(pl.col("E085") > 0)
    return E, info
