"""HFFX data: the registered universe (block HFFX, research/hypotheses.yaml, operational clarifications 2026-12-20) as
uniform bar files for the Rust kernels (crates/at-hffx) and the Python tests.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.hffx_data build      -> data/research/hffx/bars/<LEG>/<tf>.parquet

Bars: ts (bar open, ms UTC), open, high, low, close, volume, turnover [, hs_fill, hs_med, hs_p90, comm], tier (Int64 raw PIT
tier code; 0 = none). 24/7 series aggregate into complete UTC buckets; CFDs (session-only) into UTC 4 h buckets / New York
17:00 trading days with >= 50 % of the minutes. Classes:
  crypto_T1   BTCUSDT, ETHUSDT (DCX k1)                   1m..1d   DCX tiers (code 1)
  crypto_T23  DCX PIT tiers codes 2-3 (DCX k5)             5m..1d   a bar is eligible only on days with code 2 / 3
  tradfi_TT12 DCXT PIT tiers codes 1-2 (DCXT k5, k1)       1m*..1d  (* k1 names only)
  cfd         DCXT Part C BC_<SYM>_S1 bars                 1m..1d   NAS100 / SPX500 / XAUUSD llm_in_sample only
  pair        s = ln(P_A / P_B) built in Rust from two legs
Never SPY / SPYUSDT.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import altwk_data as A
from ai_trader.research import dcx_data as X
from ai_trader.research import dcxt_data as D

ROOT = A.ROOT
OUT = ROOT / "data" / "research" / "hffx"
BARS = OUT / "bars"
DAY = 86_400_000
CUTOFF_MS = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
CRYPTO_START = int(datetime(2025, 1, 1, tzinfo=UTC).timestamp() * 1000)
CRYPTO_WARM = int(datetime(2024, 12, 1, tzinfo=UTC).timestamp() * 1000)
TRADFI_START = D.START_MS
END_MS = X.HI_MS
TFS = ("1m", "5m", "15m", "1h", "4h", "1d")
TF_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": DAY}
CFD = ("NAS100", "SPX500", "XAUUSD", "USOIL.F", "UKBRENT.F", "EURUSD")
CFD_INSAMPLE_ONLY = {"NAS100", "SPX500", "XAUUSD"}
BC = D.OUT / "cache"
CACHE = ROOT / "data" / "raw" / "blackbull_cache"
# F2 / pair legs that must exist whatever their tier (eligibility for the class battery still uses the tier codes)
TRADFI_EXTRA = ("QQQUSDT", "NVDAUSDT", "XAUUSDT", "XAGUSDT", "CLUSDT", "BZUSDT")
PAIRS = {"BTC/ETH": ("BTCUSDT", "ETHUSDT"), "ETH/SOL": ("ETHUSDT", "SOLUSDT"), "SOL/AVAX": ("SOLUSDT", "AVAXUSDT"),
         "XAU/XAG": ("XAUUSDT", "XAGUSDT"), "CL/BZ": ("CLUSDT", "BZUSDT"), "USOIL/UKBRENT": ("USOIL.F", "UKBRENT.F"),
         "NAS100/SPX500": ("NAS100", "SPX500")}
CRYPTO_COST = {"taker": 5.5e-4, "maker": 2.0e-4, "slip": 2.0e-4, "hs_a": 6.21, "hs_b": -0.309, "q_usd": 300.0, "min_turn": 300_000.0}
CFD_COST = {"taker": 0.0, "maker": 0.0, "slip": 0.5e-4, "min_turn": 0.0, "q_usd": 0.0, "swap_abs": True}


def refuse_spy(syms) -> None:
    bad = [s for s in syms if "SPY" in s.upper()]
    if bad:
        raise ValueError(f"SPY / SPYUSDT is never used: {bad}")


def tradfi_cost() -> dict:
    sm = json.loads((D.OUT / "spread_model.json").read_text(encoding="utf-8"))
    return {"taker": 5.5e-4, "maker": 2.0e-4, "slip": 2.0e-4, "hs_a": sm["a"], "hs_b": sm["b"], "q_usd": 300.0, "min_turn": 300_000.0}


# ------------------------------------------------------------------ universe


def _tier_rows(path: Path) -> tuple[np.ndarray, list[str], int]:
    z = np.load(path)
    return z["codes"], [str(s) for s in z["symbols"]], int(z["day0_ms"])


def legs() -> dict[str, dict]:
    """Every single-instrument leg: {name: {kind, cls, tick, funding, cost, thr_hc, max_tier, tfs, src, insample_only}}."""
    out: dict[str, dict] = {}
    au = A.universe()["symbols"]
    codes, names, _ = _tier_rows(X.OUT / "tiers.npz")
    for i, s in enumerate(names):
        c = codes[i]
        t1 = s in X.T1
        t23 = bool(np.isin(c, (2, 3)).any())
        need = s in {x for p in PAIRS.values() for x in p} or s in ("SOLUSDT",)
        if not (t1 or t23 or need):
            continue
        if not (X.RAW / "k5" / f"{s}.parquet").exists() and not t1:
            continue
        out[s] = {"kind": "crypto", "cls": "crypto_T1" if t1 else ("crypto_T23" if t23 else None), "tick": float(au[s]["tick"]),
                  "funding": str(A.RAW / "funding" / f"{s}.parquet"), "cost": CRYPTO_COST, "thr_hc": False,
                  "max_tier": 1 if t1 else 3, "tfs": list(TFS) if t1 else list(TFS[1:]), "insample_only": False, "start_ms": CRYPTO_START}
    du = D.universe()["symbols"]
    codes, names, _ = _tier_rows(D.OUT / "tiers.npz")
    tc = tradfi_cost()
    for i, s in enumerate(names):
        if "SPY" in s.upper():
            continue
        tt12 = bool(np.isin(codes[i], (1, 2)).any())
        if not (tt12 or s in TRADFI_EXTRA):
            continue
        if not (D.RAW / "k5" / f"{s}.parquet").exists():
            continue
        has1 = (D.RAW / "k1" / f"{s}.parquet").exists()
        out[s] = {"kind": "tradfi", "cls": "tradfi_TT12" if tt12 else None, "tick": float(du[s]["tick"]),
                  "funding": str(D.RAW / "funding" / f"{s}.parquet"), "cost": tc, "thr_hc": False, "max_tier": 2,
                  "tfs": list(TFS) if has1 else list(TFS[1:]), "insample_only": False, "start_ms": TRADFI_START}
    for s in CFD:
        meta = json.loads((BC / f"BC_{s}_S1" / "meta.json").read_text(encoding="utf-8"))
        out[s] = {"kind": "cfd", "cls": "cfd", "tick": float(meta["tick"]), "funding": str(BC / f"BC_{s}_S1" / "swap.parquet"),
                  "cost": CFD_COST, "thr_hc": True, "max_tier": 1, "tfs": list(TFS), "insample_only": s in CFD_INSAMPLE_ONLY,
                  "start_ms": int(meta["first_ms"]) + 7 * DAY}
    out["US500"] = {"kind": "cfd", "cls": None, "tick": 0.01, "funding": str(BC / "BC_SPX500_S1" / "swap.parquet"), "cost": CFD_COST,
                    "thr_hc": True, "max_tier": 1, "tfs": ["1m"], "insample_only": True, "start_ms": 0, "spread_model_of": "SPX500"}
    refuse_spy(out)
    return out


def pairs(lg: dict[str, dict]) -> dict[str, dict]:
    out = {}
    for name, (a, b) in PAIRS.items():
        if a not in lg or b not in lg:
            continue
        tfs = [t for t in TFS if t in lg[a]["tfs"] and t in lg[b]["tfs"]]
        out[name] = {"kind": "pair", "cls": "pair", "legs": [a, b], "tfs": tfs,
                     "insample_only": lg[a]["insample_only"] or lg[b]["insample_only"], "start_ms": max(lg[a]["start_ms"], lg[b]["start_ms"])}
    return out


def instruments() -> dict[str, dict]:
    """The class battery: legs with a class plus the pairs."""
    lg = legs()
    out = {k: {**v, "legs": [k]} for k, v in lg.items() if v["cls"]}
    out.update(pairs(lg))
    return out


# ------------------------------------------------------------------ bars


def agg24(d: pl.DataFrame, src_ms: int, tf_ms: int) -> pl.DataFrame:
    """Complete UTC buckets of tf_ms from src_ms bars."""
    if tf_ms == src_ms:
        return d
    k = tf_ms // src_ms
    g = d.sort("ts").with_columns((pl.col("ts") // tf_ms * tf_ms).alias("b")).group_by("b", maintain_order=True).agg(
        pl.len().alias("nb"), pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
        pl.col("volume").sum(), pl.col("turnover").sum())
    return g.filter(pl.col("nb") == k).drop("nb").rename({"b": "ts"}).sort("ts")


def _tier_col(ts: np.ndarray, code_row: np.ndarray, day0: int) -> np.ndarray:
    d = (ts // DAY * DAY - day0) // DAY
    ok = (d >= 0) & (d < len(code_row))
    out = np.zeros(len(ts), np.int64)
    out[ok] = code_row[d[ok]]
    return out


def _write(name: str, tf: str, d: pl.DataFrame) -> None:
    p = BARS / name
    p.mkdir(parents=True, exist_ok=True)
    d.write_parquet(p / f"{tf}.parquet")


def build_crypto(s: str, spec: dict, codes: np.ndarray, names: list[str], day0: int) -> dict:
    row = codes[names.index(s)]
    if spec["cls"] == "crypto_T1" or "1m" in spec["tfs"]:
        src, sms = pl.read_parquet(X.RAW / "k1" / f"{s}.parquet"), 60_000
    else:
        src, sms = pl.read_parquet(X.RAW / "k5" / f"{s}.parquet"), 300_000
    src = src.filter((pl.col("ts") >= CRYPTO_WARM) & (pl.col("ts") < END_MS)).unique("ts").sort("ts")
    n = {}
    for tf in spec["tfs"]:
        b = agg24(src, sms, TF_MS[tf])
        b = b.with_columns(pl.Series("tier", _tier_col(b["ts"].to_numpy(), row, day0)))
        _write(s, tf, b)
        n[tf] = b.height
    return n


def build_tradfi(s: str, spec: dict, codes: np.ndarray, names: list[str], day0: int) -> dict:
    row = codes[names.index(s)]
    k5 = pl.read_parquet(D.RAW / "k5" / f"{s}.parquet").unique("ts").sort("ts")
    n = {}
    for tf in spec["tfs"]:
        if tf == "1m":
            b = pl.read_parquet(D.RAW / "k1" / f"{s}.parquet").unique("ts").sort("ts")
        else:
            b = agg24(k5, 300_000, TF_MS[tf])
        b = b.filter(pl.col("ts") < END_MS).with_columns(pl.Series("tier", _tier_col(b.filter(pl.col("ts") < END_MS)["ts"].to_numpy(), row, day0)))
        _write(s, tf, b)
        n[tf] = b.height
    return n


def _ny_trading_day(ts: pl.Expr) -> pl.Expr:
    """New York 17:00 rollover trading day (as the UTC ms of its NY-midnight label)."""
    loc = ts.cast(pl.Datetime("ms")).dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    return (loc.dt.offset_by("7h").dt.date().cast(pl.Datetime("ms")).dt.epoch("ms"))


def _agg_cfd(m1: pl.DataFrame, key: pl.Expr, need: int) -> pl.DataFrame:
    g = m1.sort("ts").with_columns(key.alias("b")).group_by("b", maintain_order=True).agg(
        pl.len().alias("nmin"), pl.col("ts").first().alias("t0"), pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
        pl.col("close").last(), pl.col("volume").sum(), pl.col("turnover").first(), pl.col("hs_fill").first(), pl.col("hs_med").median(),
        pl.col("hs_p90").quantile(0.9, "nearest"), pl.col("comm").last())
    return g.filter(pl.col("nmin") >= need).sort("b")


def build_cfd(s: str) -> dict:
    base = BC / f"BC_{s}_S1"
    cols = ["ts", "open", "high", "low", "close", "volume", "turnover", "hs_fill", "hs_med", "hs_p90", "comm"]
    n = {}
    m1 = None
    for tf in ("1m", "5m", "15m", "1h"):
        b = pl.read_parquet(base / f"{tf}.parquet").rename({"comm6": "comm"}).select(cols).with_columns(pl.lit(1, pl.Int64).alias("tier"))
        _write(s, tf, b)
        n[tf] = b.height
        if tf == "1m":
            m1 = b
    h4 = _agg_cfd(m1, pl.col("ts") // TF_MS["4h"] * TF_MS["4h"], 120).with_columns(pl.col("b").alias("ts"))
    _write(s, "4h", h4.select(cols).with_columns(pl.lit(1, pl.Int64).alias("tier")))
    n["4h"] = h4.height
    # daily bar labelled by its first minute's ts (unique, increasing); >= 50 % of the day's median minute count
    d1 = _agg_cfd(m1, _ny_trading_day(pl.col("ts")), 1)
    need = 0.5 * float(d1["nmin"].median())
    d1 = d1.filter(pl.col("nmin") >= need).with_columns(pl.col("t0").alias("ts"))
    _write(s, "1d", d1.select(cols).with_columns(pl.lit(1, pl.Int64).alias("tier")))
    n["1d"] = d1.height
    return n


def build_us500() -> dict:
    """US500 m1 BID bars -> mid with the SPX500 hour-of-week spread model (same underlying; F2 only)."""
    from ai_trader.research import dcxt_cache as C
    model = json.loads((BC / "spread" / "SPX500.json").read_text(encoding="utf-8"))
    cells = {k: np.asarray(v, float) for k, v in model["cells"].items()}
    b = pl.read_parquet(CACHE / "US500" / "m1.parquet").with_columns(pl.col("time_utc").dt.epoch("ms").alias("ts")).sort("ts")
    b = b.unique("ts", keep="first", maintain_order=True).filter((pl.col("low") > 0) & (pl.col("high") >= pl.col("low")))
    h = C.how_ny(b["ts"].to_numpy())
    up = 1.0 + cells["hs_med"][h]
    close = b["close"].to_numpy() * up
    d = pl.DataFrame({"ts": b["ts"], "open": b["open"].to_numpy() * up, "high": b["high"].to_numpy() * up, "low": b["low"].to_numpy() * up,
                      "close": close, "volume": b["tick_volume"].cast(pl.Float64), "turnover": np.full(b.height, 1e12),
                      "hs_fill": cells["hs_fill"][h], "hs_med": cells["hs_med"][h], "hs_p90": cells["hs_p90"][h], "comm": 3.0 / close,
                      "tier": np.ones(b.height, np.int64)})
    _write("US500", "1m", d)
    return {"1m": d.height}


def build() -> dict:
    lg = legs()
    dc, dn, d0 = _tier_rows(X.OUT / "tiers.npz")
    tc, tn, t0 = _tier_rows(D.OUT / "tiers.npz")
    log = {}
    for s, spec in lg.items():
        if spec["kind"] == "crypto":
            log[s] = build_crypto(s, spec, dc, dn, d0)
        elif spec["kind"] == "tradfi":
            log[s] = build_tradfi(s, spec, tc, tn, t0)
        elif s == "US500":
            log[s] = build_us500()
        else:
            log[s] = build_cfd(s)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "legs.json").write_text(json.dumps(lg, indent=1), encoding="utf-8")
    (OUT / "bars.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"built {len(log)} legs")
    return log


def bar_path(leg: str, tf: str) -> Path:
    return BARS / leg / f"{tf}.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "list"])
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    else:
        ins = instruments()
        by = {}
        for k, v in ins.items():
            by.setdefault(v["cls"], []).append(k)
        print(json.dumps({k: (len(v), v[:12]) for k, v in by.items()}, indent=1))


if __name__ == "__main__":
    main()
