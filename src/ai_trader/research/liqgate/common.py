"""LIQGATE shared pieces (IDEATION-9 2026-12-29i section 6, programme LIQGATE; charter v3).

Question: the live D3 gate (src/ai_trader/live/gates.py) adds a liquidation term gamma L / base with ONE pooled gamma
(0.005973, half-life 30.8 min, fitted on the 23-coin pool in November) to every symbol, and writes the 216 non-pool coins
with a recent cluster minute as proxies: BTC's release + self state plus the coin's own liquidation term (gates.py:33-36,
:543-553). Is that term earned on non-pool coins, is it calibrated after November, and are liquidation behaviours coin
traits?

Ids (research/hypotheses_pending/LIQGATE.yaml): D-LIQGATE-0 (premise outputs), H-REP-WS05-10-NP (primary), H-REP-WS05-10-NP-BTC,
H-AUD-D3LIQ-DECAY, H-TRT-LQBURST, H-TRT-LQELAST, H-MEC-LQ-LAG (secondaries, Holm), and IP-1 later reads.

Data, read-only: lake liquidations (Bybit allLiquidation, from 2026-11-08), lake flow_1m, the live gate's 1m cache
(data/live/gates_cache), lake open_interest 4h and bars 4h, the release calendar. Every read ends at AS_OF (2026-12-29 00:00
UTC). Outputs go to data/research/liqgate/ (guarded). Nothing is downloaded; config/, the lake, the live gate, desk loops and
crates are never written.

COVERAGE RULE (registered): a (symbol, minute) is covered iff the symbol has a flow_1m row in that minute (the collector was
up and subscribed) AND at least one liquidation print on any symbol has event_ts in that UTC hour. Uncovered minutes are
unknown, never zero: the R-FLOW-2 detector sees them as null (gates.liquidation_flags / flow_anomaly.liquidation_clusters),
and every liquidation sum runs over covered minutes only.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.d3x.common import boot_rr, delta_ratio, delta_rr  # noqa: F401  (tested helpers, re-exported)
from ai_trader.research.repl2b.common import fisher_z_p, holm, jsonable, norm_sf, overall, sidak, two_seg  # noqa: F401

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "liqgate"
FLOW1M = ROOT / "data" / "lake" / "flow_1m" / "venue=bybit" / "category=linear"
LIQ = ROOT / "data" / "lake" / "liquidations" / "venue=bybit"
MIN = 60_000
H1 = 3_600_000
H4 = 4 * H1
DAY = 86_400_000
SEED = 20261229
N_BOOT = 2000
N_PERM = 10_000
VERSION = "liqgate.v1"


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


AS_OF = ms(2026, 12, 29)                 # every read ends here (flow_1m ends 2026-12-28 23:59 UTC)
LIQ_START = ms(2026, 11, 8)              # first liquidation print 2026-11-08 00:46 UTC
# Internal split (post-cutoff only, one Nov-Dec regime): Part A = November, Part B = December.
PART_A = (LIQ_START, ms(2026, 12, 1))
PART_B = (ms(2026, 12, 1), AS_OF)
PARTS = {"A": PART_A, "B": PART_B}
# H-AUD-D3LIQ-DECAY only: November before 11-27 is the gate's own liquidation-mark fit window (WS05 flow1m.parquet ends
# 2026-11-26 23:58), so its parts are GATEAUD's post-fit parts (its totals then reproduce H-AUD-D3 exactly).
DECAY_A = (ms(2026, 11, 27), ms(2026, 12, 13))
DECAY_B = (ms(2026, 12, 13), AS_OF)

# ---- R-FLOW-2 episodes and windows (WS05 stage_liq conventions)
EP_GAP_MIN = 10                          # cluster minutes within 10 min merge into one episode
WIN = (0, 60)                            # registered window (0, 60] minutes after the episode's last cluster minute
EXCL_MIN = 240                           # baseline excludes [episode start, end + 240 min]
MIN_EPISODES = 3                         # per symbol and part
GATE_IMPLIED_RR = None                   # filled by gate_implied_rr()

# ---- pre-stated effects (registered)
PRESTATED = {"NP": 2.0, "NP_BTC": 1.5, "DECAY": 0.6, "BURST": 0.3, "ELAST": 0.3, "LAG": 2.0}
NP_CONTRA_MARGIN = 1.25                  # NP contradicts iff ub95 < 1.25 in both parts
DECAY_BUCKETS = ((0, 15), (15, 60), (60, 180))
DECAY_SHARE = 0.5                        # liq / (ratio - 1) >= 0.5
TRAIT_RHO = 0.2
LAG_MIN_S = 2.0
LAG_RATIO = 2.0


def gate_implied_rr(window=WIN) -> float:
    """The live gate's mean hazard ratio over (a, b] minutes after ONE cluster minute (no self / release excess):
    mean over L of 1 + gamma kappa^(L-1) / base_1m (WS05's excess_ratio_at_lag)."""
    from ai_trader.live import gates as G

    a, b = window
    L = np.arange(a + 1, b + 1)
    return float(np.mean(1.0 + G.LIQ_GAMMA * G.KAPPA_LIQ ** (L - 1) / G.LIQ_BASE_1M))


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"LIQGATE refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def out(name: str) -> Path:
    return guard(OUT / name)


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(*a, flush=True)


def part_of(t_ms, parts: dict | None = None) -> np.ndarray:
    """Part label per instant ('' outside every part). Reads PARTS at call time (later.py swaps it for a later read)."""
    import sys

    parts = parts or sys.modules[__name__].PARTS
    t = np.asarray(t_ms, np.int64)
    o = np.full(t.shape, "", dtype=object)
    for k, (lo, hi) in parts.items():
        o[(t >= lo) & (t < hi)] = k
    return o


# ============================================================================ inference helpers
def boot_ratio_days(num_by_day: np.ndarray, den_by_day: np.ndarray, B: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """UTC-day cluster bootstrap draws of sum(num) / sum(den) (rows = days)."""
    a, b = np.asarray(num_by_day, float), np.asarray(den_by_day, float)
    G = len(a)
    if G == 0:
        return np.array([])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    with np.errstate(divide="ignore", invalid="ignore"):
        return a[idx].sum(1) / b[idx].sum(1)


def p_le(draws: np.ndarray, thr: float) -> float:
    d = draws[np.isfinite(draws)]
    return float((1 + np.sum(d <= thr)) / (len(d) + 1))


def p_ge(draws: np.ndarray, thr: float) -> float:
    d = draws[np.isfinite(draws)]
    return float((1 + np.sum(d >= thr)) / (len(d) + 1))


def q05_q95(draws: np.ndarray) -> tuple[float | None, float | None]:
    d = draws[np.isfinite(draws)]
    if len(d) == 0:
        return None, None
    return float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))


def power_one_sided(effect_ln: float, se_ln: float, alpha: float = 0.05) -> float | None:
    """P(lower one-sided (1 - alpha) bound > 0 | true log effect), normal approximation."""
    if se_ln is None or not np.isfinite(se_ln) or se_ln <= 0:
        return None
    from scipy import stats

    return float(stats.norm.cdf(effect_ln / se_ln - stats.norm.ppf(1 - alpha)))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy import stats

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def residualise(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """OLS residuals of y on [1, X]."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float).reshape(len(y), -1)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def partial_spearman_perm(a: np.ndarray, b: np.ndarray, Xa: np.ndarray, Xb: np.ndarray, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Spearman of the per-part residuals (a | Xa) and (b | Xb) across coins; permutation p (coin shuffles, one-sided
    H1: rho > 0) and the Fisher z companion (n - 2 - k controls). Residuals are taken on ranks (rank-based partial)."""
    from scipy import stats

    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    if n < 8:
        return {"n": n, "rho": None, "p_perm": 1.0, "p_fisher": 1.0, "rho_raw": None}
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    Xa = np.column_stack([stats.rankdata(c) for c in np.asarray(Xa, float).reshape(n, -1).T])
    Xb = np.column_stack([stats.rankdata(c) for c in np.asarray(Xb, float).reshape(n, -1).T])
    ea, eb = residualise(ra, Xa), residualise(rb, Xb)
    rho = float(np.corrcoef(ea, eb)[0, 1])
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        if np.corrcoef(ea, eb[rng.permutation(n)])[0, 1] >= rho:
            cnt += 1
    k = Xa.shape[1]
    se = 1.0 / math.sqrt(max(n - 3 - k, 1))
    at = math.atanh(max(min(rho, 0.999999), -0.999999))
    z = at / se
    return {"n": n, "rho": rho, "p_perm": (1 + cnt) / (n_perm + 1), "p_fisher": norm_sf(z), "z_fisher": z,
            "lb95": math.tanh(at - 1.6448536269514722 * se), "ub95": math.tanh(at + 1.6448536269514722 * se),
            "rho_raw": spearman(a, b), "controls": k}


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("LIQGATE",)) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", "LIQGATE")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
