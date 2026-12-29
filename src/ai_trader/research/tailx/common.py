"""TAILX shared pieces: paths, dates, the inference helpers (re-exported from LIFE's tested module), diary / row capture.
Registered: research/hypotheses_pending/TAILX.yaml (commit 246a2f1)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.life.common import dm, holm, jsonable, nw_lrv, overall, seg_ho, seg_is, sidak  # noqa: F401

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tailx"
DAY = 86_400_000
H1 = 3_600_000
SEED = 20261229
REG_COMMIT = "246a2f1"
K = 4.0                       # the stop-cap level in risk sigmas
OWN_D = 180
TGT_D = 30
REFIT_W = 13
NB_LAG = 4


def ms(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)
IS0 = ms(2022, 1, 3)          # first refit / first scored origin (Monday)
IS1 = ms(2026, 6, 1)          # last IS origin (target ends 2026-07-01)
HO0 = ms(2026, 7, 6)
HO1 = ms(2026, 11, 23)        # last HO origin on the lake panel (target ends 2026-12-23)
BROAD_END = ms(2026, 12, 18)  # by1h / trendx data end: HO origins need t + 30 d <= this
AS_OF = datetime(2026, 12, 29, 6, 0, tzinfo=UTC)
HALF1 = (ms(2020, 10, 1), ms(2023, 10, 1))
HALF2 = (ms(2023, 10, 1), CUT)

P1 = ["BTCUSDT", "ETHUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "ADAUSDT", "DOTUSDT", "UNIUSDT", "XRPUSDT", "AAVEUSDT", "DOGEUSDT",
      "SOLUSDT", "BNBUSDT", "ETCUSDT", "FILUSDT", "TRXUSDT", "XLMUSDT", "AVAXUSDT", "NEARUSDT", "ATOMUSDT", "SUIUSDT", "ENAUSDT",
      "HYPEUSDT"]
C6 = ["BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT"]


def mondays(lo: int, hi: int) -> np.ndarray:
    """Monday 00:00 UTC origins in [lo, hi] (ms)."""
    d0 = -(-lo // DAY)
    wd = (d0 + 3) % 7               # 1970-01-01 was a Thursday -> Monday = 0
    first = d0 + ((7 - wd) % 7)
    return np.arange(first, hi // DAY + 1, 7, dtype=np.int64) * DAY


LAKE_END = ms(2026, 12, 29)


def segment(t: np.ndarray, end_ms: int = LAKE_END) -> np.ndarray:
    """'IS' / 'HO' / '' per origin (IS: t in [IS0, IS1]; HO: t >= HO0 and t + 30 d <= end of data)."""
    t = np.asarray(t, np.int64)
    s = np.full(len(t), "", dtype=object)
    s[(t >= IS0) & (t <= IS1)] = "IS"
    s[(t >= HO0) & (t + TGT_D * DAY <= end_ms)] = "HO"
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


def dsr(sr: float, n_obs: int, sr_variants: list[float], n_trials: int, skew: float = 0.0, kurt: float = 3.0) -> float | None:
    """Deflated Sharpe (Bailey & Lopez de Prado): P(true SR > SR0), SR0 = expected max of n_trials draws with the
    cross-variant variance; all SR per observation (not annualised)."""
    from scipy import stats

    v = float(np.var(sr_variants, ddof=1)) if len(sr_variants) > 1 else 0.0
    if not np.isfinite(sr) or n_obs < 3:
        return None
    g = 0.5772156649
    n = max(int(n_trials), 2)
    sr0 = math.sqrt(max(v, 0.0)) * ((1 - g) * stats.norm.ppf(1 - 1 / n) + g * stats.norm.ppf(1 - 1 / (n * math.e)))
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n_obs - 1) / den))


# ------------------------------------------------------------------------------------------------------------ capture
def diary(kind: str, title: str, body: str, hyps=(), tags=("TAILX",), sink: str = "diary_rows.jsonl") -> dict:
    """Diary entry through ai_trader.research.diary; a copy of the row goes to data/research/<block>/<sink> so the commit
    can stage exactly these lines (index.jsonl line and the markdown chunk are rebuilt from the row)."""
    from ai_trader.research import diary as D

    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with out(sink).open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
    return row


def md_chunk(row: dict) -> str:
    """The markdown text ai_trader.research.diary.entry appended for this row (no file header)."""
    ts = datetime.fromisoformat(row["ts"])
    meta = " · ".join(x for x in (", ".join(row["tags"]), ", ".join(row["hypotheses"])) if x)
    s = f"## {ts:%H:%M} UTC [{row['kind']}] {row['title']}\n"
    if meta:
        s += f"_{meta}_\n"
    s += f"\n{row['body'].strip()}\n"
    for link in row.get("links", []):
        s += f"\n- {link}"
    return s + "\n\n"
