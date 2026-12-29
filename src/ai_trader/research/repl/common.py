"""REPL shared pieces: paths, dates, segments, Binance readers, inference helpers (re-exported from LIFE's tested module),
and capture of diary rows. Block REPL (IDEATION-4 2026-12-29d section 6.4); registration research/hypotheses_pending/REPL.yaml.

Measurement only. Inputs are read-only research caches (data/research/relx, casclong, dcx, untested2, fix, tailx, fcap) and
Lake.read_asof for checks. Outputs go to data/research/repl/ (refused elsewhere). Nothing is downloaded.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.life.common import cluster_mean, dm, holm, jsonable, overall, seg_ho, seg_is, sidak  # noqa: F401
from ai_trader.research.tailx.common import md_chunk  # noqa: F401

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "repl"
BNF = ROOT / "data" / "research" / "relx" / "binance_funding"
BN1H = ROOT / "data" / "research" / "casclong" / "bn1h"
BNK = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
DCX5 = ROOT / "data" / "research" / "dcx" / "raw" / "k5"
DAY = 86_400_000
H1 = 3_600_000
MIN = 60_000
SEED = 20261229


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)                  # research.knowledge_cutoff: llm_in_sample < CUT <= clean_holdout
BN_RULE_2025 = ms(2025, 5, 2, 8)      # Binance's automatic 1 h switch at the cap is effective from 2025-05-02 08:00 UTC
AS_OF = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"REPL refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def out(name: str) -> Path:
    return guard(OUT / name)


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def bn_funding(sym: str) -> tuple[np.ndarray, np.ndarray]:
    """Binance settlement times (ms, calc_time rounded to the minute) and rates, deduplicated, sorted."""
    f = pl.read_parquet(BNF / f"{sym}.parquet").sort("ts").unique("ts", keep="last").sort("ts")
    return f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy().astype(float)


def bn_symbols() -> list[str]:
    return sorted(p.stem for p in BNF.glob("*.parquet"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("REPL",)) -> dict:
    """Diary entry through ai_trader.research.diary; a copy goes to data/research/repl/diary_rows.jsonl for staging."""
    from ai_trader.research import diary as D

    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with out("diary_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
    return row
