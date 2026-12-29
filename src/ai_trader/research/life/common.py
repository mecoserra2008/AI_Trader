"""LIFE shared pieces: paths, dates, inference helpers (DM with HLN, Holm, Sidak, clustered means, log loss, DeLong,
reliability), JSON helpers and the diary wrapper. Registered: research/hypotheses_pending/LIFE.yaml (commit ee63330)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "life"
REPORT_DIR = ROOT / "research" / "reports" / "life_2026-12-29"
DAY = 86_400_000
H1 = 3_600_000
SEED = 20261229
ALPHA = 0.05
REG_COMMIT = "ee63330"


def ms(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)
SCRAPE_END = ms(2026, 11, 27) + DAY - 1
T0_TRAIN = ms(2022, 7, 4)           # first training origin (Monday)
IS0 = ms(2023, 1, 2)                # first scored IS origin / first refit
IS1 = ms(2026, 5, 4)                # last IS origin (targets end <= 2026-06-29)
HO0 = ms(2026, 7, 6)
HO1 = ms(2026, 9, 28)               # last HO origin (targets end <= 2026-11-23)
CV1 = ms(2023, 11, 6)               # last CV origin (targets end <= 2023-12-31)
H56 = 56 * DAY
REFIT_W = 13
C_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 1.0)
BY1H_START = ms(2024, 12, 1)
TX_START = ms(2020, 3, 25)
YOUNG_L0 = ms(2024, 12, 8)          # true listings in by1h


def mondays(lo: int, hi: int) -> np.ndarray:
    """Monday 00:00 UTC origins in [lo, hi] (ms)."""
    d0 = -(-lo // DAY)
    wd = (d0 + 3) % 7               # 1970-01-01 was a Thursday -> Monday = 0
    first = d0 + ((7 - wd) % 7)
    return np.arange(first, hi // DAY + 1, 7, dtype=np.int64) * DAY


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load(name: str):
    return json.loads(out(name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------------------ inference
def nw_lrv(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    v = float(e @ e) / n
    for k in range(1, min(lag, n - 2) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    return v


def dm(d: np.ndarray, lag: int) -> dict:
    """DM on the mean of d (registered direction: mean d > 0). NW (Bartlett) variance, HLN correction with h = lag + 1,
    Student t(n - 1); p_gt = evidence for mean > 0, p_lt the opposite."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return {"n": n, "mean_d": float(d.mean()) if n else None, "t": None, "t_hln": None, "p_gt": None, "p_lt": None, "lag": lag}
    m = float(d.mean())
    se = math.sqrt(max(nw_lrv(d, lag), 1e-300) / n)
    t = m / se
    h = lag + 1
    k = (n + 1 - 2 * h + h * (h - 1) / n) / n
    th = t * math.sqrt(k) if k > 0 else t
    return {"n": n, "mean_d": m, "sd_d": float(d.std(ddof=1)), "se": se, "t": t, "t_hln": th,
            "p_gt": float(stats.t.sf(th, n - 1)), "p_lt": float(stats.t.cdf(th, n - 1)), "lag": lag}


def cluster_mean(x: np.ndarray, g: np.ndarray) -> dict:
    """Mean of x with a cluster-robust SE (clusters g), t(G - 1) reference; p_gt for mean > 0."""
    x = np.asarray(x, float)
    g = np.asarray(g)
    ok = np.isfinite(x)
    x, g = x[ok], g[ok]
    n = len(x)
    if n < 3:
        return {"n": n, "mean": float(x.mean()) if n else None, "se": None, "t": None, "p_gt": None, "p_lt": None, "G": 0}
    m = float(x.mean())
    e = x - m
    ug, inv = np.unique(g, return_inverse=True)
    s = np.bincount(inv, weights=e)
    G = len(ug)
    v = float(s @ s) / n**2 * (G / (G - 1) if G > 1 else 1.0)
    se = math.sqrt(max(v, 1e-300))
    t = m / se
    return {"n": n, "G": G, "mean": m, "se": se, "t": t, "p_gt": float(stats.t.sf(t, max(G - 1, 1))),
            "p_lt": float(stats.t.cdf(t, max(G - 1, 1)))}


def holm(p: dict) -> dict:
    items = sorted(((v if (v is not None and np.isfinite(v)) else 1.0, k) for k, v in p.items()))
    m = len(items)
    res, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        res[k] = run
    return res


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1.0 - (1.0 - float(p)) ** int(n))


def seg_is(est_pos: bool, p_reg, p_opp, thresholds_ok: bool = True) -> str:
    """STD rule, llm_in_sample: supports iff direction + p_reg < ALPHA + thresholds; contradicts iff p_opp < ALPHA."""
    if p_reg is not None and est_pos and p_reg < ALPHA and thresholds_ok:
        return "supports"
    if p_opp is not None and (not est_pos) and p_opp < ALPHA:
        return "contradicts"
    return "inconclusive"


def seg_ho(is_v: str, est_pos: bool, p_reg, p_opp, thresholds_ok: bool = True) -> str:
    if is_v == "supports" and est_pos and p_reg is not None and p_reg < ALPHA and thresholds_ok:
        return "supports"
    if p_opp is not None and (not est_pos) and p_opp < ALPHA:
        return "contradicts"
    return "inconclusive"


def overall(is_v: str, ho_v: str) -> str:
    if is_v == "supports" and ho_v == "supports":
        return "supports"
    if "contradicts" in (is_v, ho_v):
        return "contradicts"
    return "inconclusive"


# ------------------------------------------------------------------------------------------------------------ hazards
def logloss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    r = stats.rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def delong(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    """Paired DeLong test of AUC(p1) - AUC(p2) (midrank version, Sun & Xu 2014); p_gt for AUC(p1) > AUC(p2)."""
    y = np.asarray(y, bool)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return {"auc1": None, "auc2": None, "d": None, "z": None, "p_gt": None}
    aucs, v10, v01 = [], [], []
    for p in (p1, p2):
        p = np.asarray(p, float)
        tx = stats.rankdata(p[pos])
        ty = stats.rankdata(p[neg])
        tz = stats.rankdata(np.r_[p[pos], p[neg]])
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((tz[:m] - tx) / n)
        v01.append(1.0 - (tz[m:] - ty) / m)
    s = np.cov(np.vstack(v10)) / m + np.cov(np.vstack(v01)) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    dd = aucs[0] - aucs[1]
    z = dd / math.sqrt(max(var, 1e-300))
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "d": float(dd), "se": float(math.sqrt(max(var, 0))), "z": float(z),
            "p_gt": float(stats.norm.sf(z)), "n_pos": int(m), "n_neg": int(n)}


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    """Quantile-bin reliability table, Brier, base rate, calibration intercept / slope (logit of y on logit p)."""
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q[1:-1], p, side="right"), 0, bins - 1)
    tab = []
    for b in range(bins):
        k = idx == b
        if k.any():
            tab.append({"bin": b, "n": int(k.sum()), "mean_p": float(p[k].mean()), "obs": float(y[k].mean()), "events": int(y[k].sum())})
    lp = np.log(p / (1 - p))
    cal: dict = {"intercept": None, "slope": None}
    if 0 < y.sum() < len(y):
        try:
            import statsmodels.api as sm

            r = sm.Logit(y, sm.add_constant(lp)).fit(disp=0)
            cal = {"intercept": float(r.params[0]), "slope": float(r.params[1])}
            r0 = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
            cal["intercept_given_slope1"] = float(r0.params[0])
        except Exception as e:  # noqa: BLE001
            cal["error"] = str(e)
    return {"table": tab, "brier": float(np.mean((p - y) ** 2)), "base_rate": float(y.mean()), "mean_p": float(p.mean()),
            "n": int(len(y)), "events": int(y.sum()), **cal}


# ------------------------------------------------------------------------------------------------------------ diary
def diary(kind: str, title: str, body: str, hyps=(), tags=("LIFE",)) -> dict:
    """Diary entry through ai_trader.research.diary; a copy of the row goes to data/research/life/diary_rows.jsonl so the
    commit can stage exactly these lines."""
    from ai_trader.research import diary as D

    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with out("diary_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
    return row
