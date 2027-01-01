"""Late-key table for D-KNOWNTS-RERUN: DCHK18's write-time method (research.cryup.dchk_knownts.late_tables, imported and
run unchanged, read only) reduced to the LATE live-phase keys: event_ts >= 2026-11-15 and first regular write time more
than 60 min after known_ts.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name knowts --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -m ai_trader.research.dchk19b.latekeys

Output: data/research/dchk19b/late_alt.parquet (source, series_id, entity, e, k, w in ms) and late_bars.parquet (venue,
price_type, freq, symbol, e, k, w), with a summary (late_keys.json, sha256 of both files).
"""

from __future__ import annotations

import hashlib

import polars as pl

from . import common as C

ALT_SOURCE = {"alt:deribit_dvol": "deribit", "alt:deribit_funding": "deribit", "alt:svi": "deribit_svi",
              "alt:fear_greed": "alternative_me", "alt:stablecoins": "defillama"}


def bars_class(cls: str) -> tuple[str, str, str]:
    """'venue=bybit/price_type=last/freq=1h' parts of a dchk_knownts BARS class."""
    from ai_trader.research.cryup import dchk_knownts as K

    parts = dict(x.split("=") for x in K.BARS[cls].split("/"))
    return parts["venue"], parts["price_type"], parts["freq"]


def reduce(tab: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Keep the late keys; attach the class's fixed key parts."""
    alt, bars = [], []
    for cls, d in tab.items():
        if d.height == 0:
            continue
        late = d.filter(pl.col("late"))
        if cls.startswith("alt:"):
            alt.append(late.select(pl.lit(ALT_SOURCE[cls]).alias("source"), pl.col("series_id"), pl.col("entity"), "e", "k", "w",
                                   pl.lit(cls).alias("cls")))
        else:
            v, p, f = bars_class(cls)
            bars.append(late.select(pl.lit(v).alias("venue"), pl.lit(p).alias("price_type"), pl.lit(f).alias("freq"), pl.col("symbol"),
                                    "e", "k", "w", pl.lit(cls).alias("cls")))
    a = pl.concat(alt, how="vertical_relaxed") if alt else pl.DataFrame()
    b = pl.concat(bars, how="vertical_relaxed") if bars else pl.DataFrame()
    return a, b


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run() -> dict:
    from ai_trader.research.cryup import dchk_knownts as K

    C.log("late tables (DCHK18 method)")
    tab = K.late_tables()
    summ = K.summary(tab)
    a, b = reduce(tab)
    pa, pb = C.guard(C.OUT / "late_alt.parquet"), C.guard(C.OUT / "late_bars.parquet")
    a.write_parquet(pa)
    b.write_parquet(pb)
    out = {"class_summary": summ, "late_alt_keys": a.height, "late_bar_keys": b.height,
           "late_alt_by_cls": {r["cls"]: r["len"] for r in a.group_by("cls").len().to_dicts()} if a.height else {},
           "late_bars_by_cls": {r["cls"]: r["len"] for r in b.group_by("cls").len().to_dicts()} if b.height else {},
           "sha256": {"late_alt.parquet": sha(pa), "late_bars.parquet": sha(pb)}}
    C.save("late_keys.json", out)
    C.log("late keys", out["late_alt_by_cls"], out["late_bars_by_cls"])
    return out


if __name__ == "__main__":
    run()
