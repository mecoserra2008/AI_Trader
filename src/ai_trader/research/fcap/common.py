"""FCAP shared pieces: paths, dates, thresholds, inference helpers (re-exported from LIFE's tested module), capture of
diary / result rows. Registered: research/hypotheses_pending/FCAP.yaml (commit 00a45f7)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.life.common import (auc, delong, dm, holm, jsonable, logloss, overall, reliability, seg_ho,  # noqa: F401
                                            seg_is, sidak)
from ai_trader.research.tailx.common import md_chunk  # noqa: F401

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "fcap"
DAY = 86_400_000
H1 = 3_600_000
SEED = 20261229
REG_COMMIT = "00a45f7"
PIN8 = 0.0001                 # the clamp pin per 8 h (0.01 % x interval / 8 per settlement)
THR = 0.0030                  # extreme day: |daily excess over the pin| >= 0.30 %
THR_END = 0.0015              # H-FCAP-3 episode end
THRS = (0.0015, 0.0030, 0.0060)
H_D = 7                       # target horizon (days)
DECIDE_LAG = 60_000           # decisions 60 s after the origin
AS_OF = datetime(2026, 12, 29, 6, 0, tzinfo=UTC)

LAKE23 = ["BTCUSDT", "ETHUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "ADAUSDT", "DOTUSDT", "UNIUSDT", "XRPUSDT", "AAVEUSDT", "DOGEUSDT",
          "SOLUSDT", "BNBUSDT", "ETCUSDT", "FILUSDT", "TRXUSDT", "XLMUSDT", "AVAXUSDT", "NEARUSDT", "ATOMUSDT", "SUIUSDT", "ENAUSDT",
          "HYPEUSDT"]


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def day(y: int, m: int, d: int) -> int:
    return ms(y, m, d) // DAY


CUT_D = day(2026, 7, 1)
IS0_D, IS1_D = day(2022, 1, 1), day(2026, 6, 24)
HO0_D, HO1_D = day(2026, 7, 1), day(2026, 12, 11)
LAKE_LAST_D = day(2026, 12, 28)       # last complete lake funding day
BROAD_LAST_D = day(2026, 12, 17)      # last complete broad funding day (data end 2026-12-18)
LAKE_START, BY1H_START = ms(2020, 3, 25), ms(2024, 12, 1)
REFITS_D = [day(y, m, 1) for y in range(2022, 2027) for m in (1, 4, 7, 10) if day(y, m, 1) <= day(2026, 10, 1)]
# H-FCAP-2 (8h origins)
F2_REFITS = [ms(2025, 7, 1), ms(2025, 10, 1), ms(2026, 1, 1), ms(2026, 4, 1), ms(2026, 7, 1), ms(2026, 10, 1)]
F2_IS = (ms(2025, 7, 1), ms(2026, 6, 27, 16))
F2_HO = (ms(2026, 7, 1), ms(2026, 12, 15, 16))
F2_H = 72 * H1


def seg_day(D: np.ndarray) -> np.ndarray:
    D = np.asarray(D, np.int64)
    s = np.full(len(D), "", dtype=object)
    s[(D >= IS0_D) & (D <= IS1_D)] = "IS"
    s[(D >= HO0_D) & (D <= HO1_D)] = "HO"
    return s


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load(name: str):
    return json.loads(out(name).read_text(encoding="utf-8"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("FCAP",)) -> dict:
    from ai_trader.research import diary as D

    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with out("diary_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
    return row
