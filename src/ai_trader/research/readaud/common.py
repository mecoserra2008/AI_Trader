"""READAUD shared pieces: paths, segments, loaders (recorded desk snapshots, altwk / lake funding, lake bars, liquidations)
and inference helpers (cluster bootstraps of a median and of a share; DM, Holm and Sidak are LIFE's tested ones).

Every lake read goes through Lake.read_asof with an explicit as_of. Recorded snapshots are read one file at a time.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.life.common import dm, holm, jsonable, nw_lrv, overall, seg_ho, seg_is, sidak  # noqa: F401

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "readaud"
DESK = ROOT / "research" / "desk"
ALTF = ROOT / "data" / "research" / "altwk" / "raw" / "funding"
H1 = 3_600_000
DAY = 86_400_000
SEED = 20261229
ALPHA = 0.05
CUT = datetime(2026, 7, 1, tzinfo=UTC)
CUT_MS = int(CUT.timestamp() * 1000)
ALTWK_END_MS = int(datetime(2026, 12, 18, 16, tzinfo=UTC).timestamp() * 1000)   # last settlement every live perp has
# "now" for full-history lake reads: rows are final (known) long before this; every read is still filtered to as_of
LAKE_AS_OF = datetime(2026, 12, 29, 7, 0, tzinfo=UTC)
TRADFI_TYPES = ("stock", "ETF", "etf", "commodity", "forex", "innovation")
GOLD_LINKED = frozenset({"XAUTUSDT", "PAXGUSDT"})


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def utc(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> datetime:
    return datetime(y, m, d, h, mi, tzinfo=UTC)


def save(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(jsonable(obj), indent=1, default=float), encoding="utf-8")
    return p


def load_json(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ recorded snapshots
def snapshot_dirs(lo: datetime | None = None, hi: datetime | None = None) -> list[Path]:
    """research/desk/<date>/<HHMM>/ directories holding an xs.json, in time order (by the directory name)."""
    out = []
    for d in sorted(DESK.glob("20??-??-??")):
        for s in sorted(d.iterdir()):
            if (s / "xs.json").is_file():
                t = datetime.strptime(f"{d.name} {s.name}", "%Y-%m-%d %H%M").replace(tzinfo=UTC)
                if (lo is None or t >= lo) and (hi is None or t < hi):
                    out.append(s)
    return out


def iter_xs(lo: datetime | None = None, hi: datetime | None = None) -> Iterator[tuple[Path, dict]]:
    for s in snapshot_dirs(lo, hi):
        try:
            yield s, json.loads((s / "xs.json").read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue


# ------------------------------------------------------------------------------------------------ lake
_LAKE = None


def lake():
    global _LAKE
    if _LAKE is None:
        from ai_trader.storage.lake import Lake

        _LAKE = Lake()
        _LAKE.con.execute("SET threads = 1")
        _LAKE.con.execute("SET memory_limit = '600MB'")
    return _LAKE


def lake_bars(price_type: str, symbols: list[str] | None, start: datetime | None, as_of: datetime = LAKE_AS_OF,
              freq: str = "1h", end: datetime | None = None) -> pl.DataFrame:
    return lake().read_asof("bars", as_of, symbols=symbols, start=start, end=end,
                            filters={"venue": "bybit", "price_type": price_type, "freq": freq},
                            columns=["symbol", "event_ts", "close_ts", "open", "high", "low", "close", "known_ts"]).sort(["symbol", "event_ts"])


def lake_funding(symbols: list[str] | None, start: datetime | None, as_of: datetime = LAKE_AS_OF) -> pl.DataFrame:
    return lake().read_asof("funding", as_of, symbols=symbols, start=start, filters={"venue": "bybit"},
                            columns=["symbol", "event_ts", "rate", "known_ts"]).sort(["symbol", "event_ts"])


def lake_symbol_types(as_of: datetime = LAKE_AS_OF) -> dict[str, str]:
    """Latest instruments snapshot's symbol_type per symbol ('' = plain crypto)."""
    d = lake().read_asof("instruments", as_of, columns=None)
    if d.height == 0 or "symbol_type" not in d.columns:
        return {}
    d = d.sort("event_ts").group_by("symbol").agg(pl.col("symbol_type").last())
    return {s: (t or "") for s, t in zip(d["symbol"].to_list(), d["symbol_type"].to_list(), strict=True)}


def is_tradfi(sym: str, types: dict[str, str]) -> bool:
    return types.get(sym, "") in TRADFI_TYPES


# ------------------------------------------------------------------------------------------------ altwk funding
def altwk_symbols() -> list[str]:
    return sorted(p.stem for p in ALTF.glob("*.parquet"))


def altwk_funding(sym: str) -> tuple[np.ndarray, np.ndarray]:
    d = pl.read_parquet(ALTF / f"{sym}.parquet").sort("ts")
    return d["ts"].to_numpy().astype(np.int64), d["rate"].to_numpy().astype(float)


# ------------------------------------------------------------------------------------------------ inference
def boot_median(y: np.ndarray, g: np.ndarray, B: int = 2000, seed: int = SEED) -> np.ndarray:
    """Cluster bootstrap of the median: resample clusters g with replacement; -inf values are allowed (lowest rank)."""
    y = np.asarray(y, float)
    ug, inv = np.unique(np.asarray(g), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    ys = y[order]
    starts = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(ug)))]
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(ug), len(ug))
        out[b] = np.median(np.concatenate([ys[starts[k]:starts[k + 1]] for k in pick]))
    return out


def boot_ratio_of_sums(num: np.ndarray, den: np.ndarray, g: np.ndarray, B: int = 2000, seed: int = SEED) -> np.ndarray:
    """Cluster bootstrap of sum(num) / sum(den) (a share or a rate), clusters g."""
    ug, inv = np.unique(np.asarray(g), return_inverse=True)
    sn = np.bincount(inv, weights=np.asarray(num, float), minlength=len(ug))
    sd = np.bincount(inv, weights=np.asarray(den, float), minlength=len(ug))
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))
        d = float(w @ sd)
        out[b] = float(w @ sn) / d if d > 0 else np.nan
    return out


def boot_mean(x: np.ndarray, g: np.ndarray, B: int = 4000, seed: int = SEED) -> np.ndarray:
    return boot_ratio_of_sums(np.asarray(x, float), np.ones(len(x)), g, B, seed)


def p_le(draws: np.ndarray, thr: float) -> float:
    """Bootstrap p for H0 'statistic >= thr' against H1 'statistic < thr': share of draws >= thr (with +1 smoothing)."""
    d = draws[np.isfinite(draws)]
    return float((1 + np.sum(d >= thr)) / (1 + len(d)))


def p_ge(draws: np.ndarray, thr: float) -> float:
    """Bootstrap p for H0 'statistic <= thr' against H1 'statistic > thr'."""
    d = draws[np.isfinite(draws)]
    return float((1 + np.sum(d <= thr)) / (1 + len(d)))


def iso_week(t_ms: np.ndarray) -> np.ndarray:
    """Cluster id = Monday-anchored UTC week index (epoch Monday 1970-01-05)."""
    return ((np.asarray(t_ms, np.int64) - 345_600_000) // (7 * DAY)).astype(np.int64)


def day_id(t_ms: np.ndarray) -> np.ndarray:
    return (np.asarray(t_ms, np.int64) // DAY).astype(np.int64)


def weekday_factors() -> dict[str, float]:
    """R-ML-1 weekday variance factors exactly as execution.gate.BiasGate._weekday_factors parses them (Tue-Fri fill the
    week to 7). Imported from the live module (read-only)."""
    import re

    import yaml

    from ai_trader.execution.gate import WD_DEFAULT
    wf = dict(WD_DEFAULT)
    rules = yaml.safe_load((ROOT / "research" / "rules.yaml").read_text(encoding="utf-8"))
    rules = rules if isinstance(rules, list) else rules.get("rules", [])
    r = next((x for x in rules if x.get("id") == "R-ML-1"), None)
    if r:
        t = str(r["then"])
        for day, key in (("Saturday", "Sat"), ("Sunday", "Sun"), ("Monday", "Mon")):
            m = re.search(rf"{day} about ([0-9.]+)x", t)
            if m:
                wf[key] = float(m.group(1))
    rest = (7.0 - wf["Sat"] - wf["Sun"] - wf["Mon"]) / 4.0
    return {"Mon": wf["Mon"], "Tue": rest, "Wed": rest, "Thu": rest, "Fri": rest, "Sat": wf["Sat"], "Sun": wf["Sun"]}


def finite(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


__all__ = ["ALPHA", "CUT", "DAY", "H1", "OUT", "SEED", "boot_mean", "boot_median", "boot_ratio_of_sums", "day_id", "dm", "holm",
           "iso_week", "lake_bars", "lake_funding", "ms", "overall", "p_ge", "p_le", "save", "seg_ho", "seg_is", "sidak",
           "snapshot_dirs", "timedelta", "utc", "weekday_factors"]
