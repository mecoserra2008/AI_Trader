"""FIX shared pieces: paths, segments, switch detection on settlement spacing, and helpers (inference re-exported from
LIFE's tested module). Block FIX (IDEATION 2026-12-29c section 6.3): Bybit funding-interval switches at the cap.

Switch detection works on settlement timestamps only (no rates), so it can be run before registration (D-FIX-0).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.life.common import cluster_mean, dm, holm, jsonable, overall, seg_ho, seg_is, sidak  # noqa: F401

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "fix"
ALTF = ROOT / "data" / "research" / "altwk" / "raw" / "funding"
BY1H = ROOT / "data" / "research" / "casclong" / "by1h"
DAY = 86_400_000
H1 = 3_600_000
MIN = 60_000
SEED = 20261229
GRID = (60, 120, 240, 480)          # Bybit settlement intervals (minutes)
N_STAND = 3                         # spacings that must agree to define the standing interval
KNOWN_LAG = 2_000                   # altwk ts are settlement times; known 2 s later (checked against the lake)


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


IS0, CUT, HO1 = ms(2024, 12, 1), ms(2026, 7, 1), ms(2026, 12, 18)   # HO entries end with the altwk data (complete 24 h)
DATA_END = ms(2026, 12, 18, 21)                                      # altwk funding as_of (universe.json 2026-12-18 21:07)


def segment(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, np.int64)
    s = np.full(len(t), "", dtype=object)
    s[(t >= IS0) & (t < CUT)] = "IS"
    s[(t >= CUT) & (t < HO1)] = "HO"
    return s


def spacings(ts: np.ndarray) -> np.ndarray:
    """Spacing in minutes ending at each print (NaN for the first)."""
    ts = np.asarray(ts, np.int64)
    s = np.full(len(ts), np.nan)
    s[1:] = np.diff(ts) / MIN
    return s


def detect(ts: np.ndarray, n_stand: int = N_STAND) -> list[dict]:
    """Interval-shortening onsets from settlement times alone.

    Print i is an onset if (a) the previous n_stand spacings are equal (= the standing interval m, on the grid), and
    (b) its own spacing s_i is on the grid and shorter than m. It is confirmed if the next spacing equals s_i; the
    confirmation print j = i + 1 is the entry time tau (the switch is then shown by two short spacings). Returns dicts with
    i, j (or None), t_on, tau (or None), m_prev, m_new."""
    ts = np.asarray(ts, np.int64)
    s = spacings(ts)
    out = []
    for i in range(n_stand + 1, len(ts)):
        prev = s[i - n_stand:i]
        m = prev[0]
        if not (np.all(prev == m) and m in GRID and s[i] in GRID and s[i] < m):
            continue
        j = i + 1 if (i + 1 < len(ts) and s[i + 1] == s[i]) else None
        out.append({"i": i, "j": j, "t_on": int(ts[i]), "tau": int(ts[j]) if j is not None else None,
                    "m_prev": int(m), "m_new": int(s[i])})
    return out


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load(name: str):
    return json.loads(out(name).read_text(encoding="utf-8"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("FIX",)) -> dict:
    from ai_trader.research import diary as D

    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with out("diary_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
    return row
