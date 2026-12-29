"""GATEAUD shared pieces: paths, segment dates, the comparators' live constants and small inference helpers.

Block GATEAUD (IDEATION-4 2026-12-29d section 6.1; charter v3): audits of live gates and risk-engine parameters.
Measurement only: nothing here writes to a live file, a config or the lake. Derived data go to data/research/gateaud/.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research.life.common import holm, jsonable, nw_lrv, sidak  # noqa: F401  (tested helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "gateaud"
GATES_CACHE = ROOT / "data" / "live" / "gates_cache"
DAY = 86_400_000
H1 = 3_600_000
MIN = 60_000
SEED = 20261229
N_BOOT = 2000
VERSION = "gateaud.v1"


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def dt(t_ms: int) -> datetime:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC)


def iso(t_ms: int | None) -> str | None:
    return None if t_ms is None else dt(t_ms).strftime("%Y-%m-%dT%H:%M:%SZ")


CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff
AS_OF = datetime(2026, 12, 29, 0, 0, tzinfo=UTC)   # every lake read is as of this instant (data end 2026-12-28 24:00)
DATA_END = ms(2026, 12, 29)

# ---- AUD-D3: the WS05 liquidation-mark fit panel ends 2026-11-26 23:58 UTC (data/research/ws05/flow1m.parquet)
D3_FIT_END = ms(2026, 11, 27)              # first post-fit minute
D3_A = (ms(2026, 11, 27), ms(2026, 12, 13))
D3_B = (ms(2026, 12, 13), ms(2026, 12, 29))
D3_C = (ms(2027, 1, 1), ms(2027, 1, 31))   # IP-1 later read (30 days), read on or after 2027-02-01

# ---- AUD-CAP
CAP_IS = (ms(2022, 1, 1), CUT)
CAP_HO = (CUT, DATA_END)
CAP_N = 150
CAP_TRUTH_K = 6.0                          # the hard upper bound of the stop-cap bounds (config/risk.yaml:42)

# ---- AUD-CORR (weekly Monday origins; outcome = next 720 h)
CORR_IS = (ms(2021, 1, 4), ms(2026, 5, 26))   # last IS origin 2026-05-25: window ends 2026-06-24 < cutoff
CORR_HO = (ms(2026, 7, 6), ms(2026, 11, 24))  # last HO origin 2026-11-23: window ends 2026-12-23 <= data end
CORR_L = (ms(2027, 1, 4), ms(2027, 6, 29))    # later read origins; read on or after 2027-08-01
CORR_W = 720
CORR_MIN_OBS = 300
CORR_THR = 0.70
CORR_STRESS_LOOKBACK = 2160                # 90 days of hours for BTC's trailing |r| decile
CORR_MIN_STRESS = 30
CORR_BAR = 0.30
CORR_LB = 0.15
CORR_NW_LAG = 8

# ---- AUD-NU
NU = {"4h": 3.53, "1d": 3.57}
NU_KS = (3.0, 4.0, 5.0)
NU_IS = (ms(2022, 1, 1), CUT)
NU_HO = (CUT, DATA_END)
NU_L = (ms(2027, 1, 1), ms(2027, 7, 1))    # later read, on or after 2027-07-15
NU_BAND = (0.8, 1.25)

# ---- TRT-JMP (flow_1m; 2026-11-22 is missing in every flow table)
JMP_A = (ms(2026, 11, 7), ms(2026, 12, 3))
JMP_B = (ms(2026, 12, 3), ms(2026, 12, 28))   # flow_1m ends 2026-12-27
JMP_MIN_JUMPS_A = 30
JMP_MIN_COVER = 0.5

# ---- AUD-PTP
PTP_K = (1.5, 2.5, 4.0)                    # stop distance in 4h sigmas
PTP_M = (1.5, 2.0, 3.0)                    # target in R
PTP_HOLD = 56 * DAY                        # 8 weeks (execution.gate SIM_BARS horizon)
PTP_IS = (ms(2021, 1, 1), ms(2026, 5, 1))  # last IS origin 2026-04-30 (+56 d < cutoff)
PTP_HO = (CUT, ms(2026, 11, 1))            # last HO origin 2026-10-31 (+56 d <= data end)
PTP_L = (ms(2027, 1, 1), ms(2027, 5, 1))   # later read origins, read on or after 2027-07-01
PTP_BAND = 0.02
PTP_NW_LAG = 60


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load_json(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def mondays(lo: int, hi: int) -> np.ndarray:
    """Monday 00:00 UTC instants in [lo, hi)."""
    d = dt(lo).replace(hour=0, minute=0, second=0, microsecond=0)
    d = d + timedelta(days=(7 - d.weekday()) % 7)
    out_, t = [], int(d.timestamp() * 1000)
    while t < hi:
        if t >= lo:
            out_.append(t)
        t += 7 * DAY
    return np.asarray(out_, np.int64)


def t_tail(k: float, nu: float) -> float:
    """P(|X| > k) for a unit-variance Student-t with nu degrees of freedom."""
    from scipy import stats

    return float(2.0 * stats.t.sf(k * math.sqrt(nu / (nu - 2.0)), nu))


def nw_se_mean(x: np.ndarray, lag: int) -> float:
    """Newey-West (Bartlett) standard error of the mean of x."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan")
    return math.sqrt(max(nw_lrv(x, lag), 0.0) / len(x))


def ratio_nw(c: np.ndarray, n: np.ndarray, lag: int) -> dict:
    """Pooled share sum(c) / sum(n) over origins, NW standard error via the linearised residuals c_t - s n_t."""
    c, n = np.asarray(c, float), np.asarray(n, float)
    keep = n > 0
    c, n = c[keep], n[keep]
    if n.sum() <= 0:
        return {"share": float("nan"), "se": float("nan"), "origins": 0, "n": 0}
    s = float(c.sum() / n.sum())
    e = c - s * n
    T = len(e)
    se = math.sqrt(max(nw_lrv(e, lag), 0.0) * T) / float(n.sum()) if T >= 3 else float("nan")
    return {"share": s, "se": se, "origins": int(T), "n": int(n.sum()), "count": int(c.sum())}


def norm_sf(z: float) -> float:
    return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def cluster_boot_ratio(num: np.ndarray, den: np.ndarray, groups: np.ndarray, *, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Bootstrap draws of sum(num) / sum(den), resampling whole groups (e.g. UTC days) with replacement."""
    g = np.asarray(groups)
    ug, inv = np.unique(g, return_inverse=True)
    sn = np.bincount(inv, weights=np.asarray(num, float), minlength=len(ug))
    sd = np.bincount(inv, weights=np.asarray(den, float), minlength=len(ug))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return sn[idx].sum(1) / sd[idx].sum(1)


def holm_by_segment(p: dict[str, float | None]) -> dict[str, float]:
    return holm({k: (1.0 if v is None or not np.isfinite(v) else float(v)) for k, v in p.items()})
