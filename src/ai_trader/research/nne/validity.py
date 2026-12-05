"""NNE validity layer: segments, sealed in-sample access, purged k-fold, reusable holdout, online FDR, deflation.

Design (research/reports/nne_design_2026-12-05.md, section 1). Layers:
  L0  every fit and every model selection uses llm_in_sample rows only (t + 24 h <= 2026-07-01 00:00 UTC), through
      `insample_view`; folds are blocked by UTC day, purged (label windows overlapping the test block) and embargoed.
  L1  every trial is logged (registry.py) and the winner of a generation is deflated against all trials of that
      generation and earlier (`deflated_t`, Bailey & Lopez de Prado 2014 expected-maximum correction).
  L2  clean_holdout (2026-07-01 .. 2026-12-04, already read once by NNX stage 2) answers only through `Thresholdout`
      (Dwork et al. 2015) with a fixed budget per generation and coarse released values.
  L3  each registered hypothesis has exactly one confirm p-value; p-values enter one LORD++ stream (Ramdas et al. 2017)
      across all generations, in registration order. "supports" needs the LORD++ rejection AND the protocol's Holm rule.
  L4  any winner is frozen at registration and must pass a forward test before desk use (forward_window).
The complexity budget (`budget_iut`) keeps a new architecture only if it beats NNX-Q AND the linear quantile model on the
same inputs and rows (intersection-union test: p = max of the two one-sided p-values).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

HOUR = 3600 * 1_000_000
DAY = 24 * HOUR
H = (1, 4, 24)
MAX_H = 24
KNOWLEDGE_CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
CUT = int(KNOWLEDGE_CUTOFF.timestamp() * 1_000_000)
HOLDOUT_END = datetime(2026, 12, 5, tzinfo=UTC)  # labels of the clean_holdout close by this time (NNX convention)
FORWARD_START = date(2026, 12, 6)  # first forward day for NNE generation-1 registrations (registered 2026-12-05)
EXCLUDED_SYMBOLS = frozenset({"SPYUSDT"})


class HoldoutSealed(PermissionError):
    """Raised when code outside the Thresholdout / confirm path tries to use clean_holdout rows."""


# ------------------------------------------------------------------ segments / sealed view


def segment_of(ts_us, h: int = MAX_H) -> np.ndarray:
    """'llm_in_sample' if the h-hour label closes by the cutoff, 'clean_holdout' if the origin is on or after it, else ''."""
    ts = np.asarray(ts_us, dtype=np.int64)
    out = np.full(ts.shape, "", dtype=object)
    out[ts + h * HOUR <= CUT] = "llm_in_sample"
    out[ts >= CUT] = "clean_holdout"
    return out


def insample_mask(ts_us, h: int = MAX_H) -> np.ndarray:
    return np.asarray(ts_us, dtype=np.int64) + h * HOUR <= CUT


def assert_insample(ts_us, h: int = MAX_H) -> None:
    """Every row must have its longest label closed before the cutoff."""
    ts = np.asarray(ts_us, dtype=np.int64)
    if ts.size and not insample_mask(ts, h).all():
        bad = int((~insample_mask(ts, h)).sum())
        raise HoldoutSealed(f"{bad} rows have labels past the knowledge cutoff (in-sample-only code path)")


def insample_view(P: dict) -> dict:
    """Copy-free view of a panel dict with every hour whose 24 h label is not closed by the cutoff removed.

    The targets Z of the remaining rows are masked per horizon (t + h > cutoff -> NaN). Arrays indexed by time are cut
    along axis 0; everything else is passed through. The returned dict carries `sealed=True`."""
    ts = np.asarray(P["ts"], dtype=np.int64)
    keep = int(np.searchsorted(ts, CUT, side="left"))  # hours with ts < CUT
    T = len(ts)
    out = {}
    for k, v in P.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == T and k != "symbols":
            out[k] = v[:keep]
        else:
            out[k] = v
    if "Z" in out:
        Z = np.array(out["Z"], copy=True)
        tsk = ts[:keep]
        for j, h in enumerate(H):
            Z[tsk + h * HOUR > CUT, ..., j] = np.nan
        out["Z"] = Z
    out["sealed"] = True
    return out


# ------------------------------------------------------------------ purged, embargoed folds


@dataclass(frozen=True)
class Fold:
    k: int
    train: np.ndarray  # boolean masks over the given rows
    test: np.ndarray
    test_lo: int  # us, first test origin
    test_hi: int  # us, last test origin


def _days(ts: np.ndarray) -> np.ndarray:
    return (np.asarray(ts, dtype=np.int64) // DAY).astype(np.int64)


def purge_embargo(ts: np.ndarray, test_lo: int, test_hi: int, h_max: int = MAX_H, embargo_h: int = MAX_H) -> np.ndarray:
    """Boolean mask of rows that may be TRAINED on next to a test block [test_lo, test_hi] (origins, us).

    A row t is dropped if its label window [t, t + h_max] overlaps the test rows' label span [test_lo, test_hi + h_max]
    (purge), or if it starts inside the embargo (test_hi + h_max, test_hi + h_max + embargo_h] after the test block."""
    t = np.asarray(ts, dtype=np.int64)
    overlap = (t + h_max * HOUR > test_lo) & (t <= test_hi + h_max * HOUR)
    emb = (t > test_hi + h_max * HOUR) & (t <= test_hi + (h_max + embargo_h) * HOUR)
    return ~(overlap | emb)


def blocked_kfold(ts_us, k: int = 5, h_max: int = MAX_H, embargo_h: int = MAX_H, insample_only: bool = True) -> list[Fold]:
    """k contiguous day blocks over the rows' UTC days; train = all other rows after purge + embargo.

    With insample_only (default), rows past the cutoff raise HoldoutSealed."""
    ts = np.asarray(ts_us, dtype=np.int64)
    if insample_only:
        assert_insample(ts, h_max)
    d = _days(ts)
    ud = np.unique(d)
    if len(ud) < k:
        raise ValueError("fewer days than folds")
    edges = np.linspace(0, len(ud), k + 1).round().astype(int)
    folds = []
    for i in range(k):
        dset = ud[edges[i]:edges[i + 1]]
        te = (d >= dset[0]) & (d <= dset[-1])
        lo, hi = int(ts[te].min()), int(ts[te].max())
        tr = ~te & purge_embargo(ts, lo, hi, h_max, embargo_h)
        folds.append(Fold(i, tr, te, lo, hi))
    return folds


def walk_forward(ts_us, starts_us: list[int], h_max: int = MAX_H, embargo_h: int = MAX_H, insample_only: bool = True) -> list[Fold]:
    """Expanding walk-forward: fold i tests [starts[i], starts[i+1]) and trains on rows whose labels close before starts[i]
    minus the embargo."""
    ts = np.asarray(ts_us, dtype=np.int64)
    if insample_only:
        assert_insample(ts, h_max)
    folds = []
    for i, s in enumerate(starts_us):
        e = starts_us[i + 1] if i + 1 < len(starts_us) else int(ts.max()) + 1
        te = (ts >= s) & (ts < e)
        if not te.any():
            continue
        tr = ts + (h_max + embargo_h) * HOUR <= s
        folds.append(Fold(i, tr, te, int(ts[te].min()), int(ts[te].max())))
    return folds


def inner_val(ts_us, train: np.ndarray, test_lo: int, frac: float = 0.15, h_max: int = MAX_H) -> tuple[np.ndarray, np.ndarray]:
    """Early-stopping block inside a fold's training rows: the `frac` of training days closest BEFORE the test block (the
    first training days after it when the test block is first), purged from the fit rows by h_max. Returns (fit, val)."""
    ts = np.asarray(ts_us, dtype=np.int64)
    d = _days(ts)
    td = np.unique(d[train])
    n = max(1, int(round(len(td) * frac)))
    before = td[td < test_lo // DAY]
    vd = before[-n:] if len(before) >= n else td[td > test_lo // DAY][:n]
    val = train & np.isin(d, vd)
    lo, hi = int(ts[val].min()), int(ts[val].max())
    fit = train & ~val & purge_embargo(ts, lo, hi, h_max, h_max)
    return fit, val


# ------------------------------------------------------------------ hashing


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def data_hash(*arrays, meta: dict | None = None) -> str:
    h = hashlib.sha256()
    if meta:
        h.update(json.dumps(meta, sort_keys=True, default=str).encode())
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ deflation over trials


def expected_max_z(n: int) -> float:
    """E[max of n iid N(0,1)] (Bailey & Lopez de Prado 2014 approximation; 0 for n <= 1)."""
    if n <= 1:
        return 0.0
    from scipy.stats import norm

    g = 0.5772156649
    return float((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * math.e)))


def deflated_t(t_best: float, t_trials, n_eff: int | None = None) -> dict:
    """Deflate the best trial's t-statistic for the number of trials.

    Threshold t* = sd(t_trials) * E[max z over N] (N = n_eff or the number of trials; sd floored at 1 because the null t has
    unit variance). Returns t*, the margin t_best - t*, and the one-sided p of the margin under N(0, 1)."""
    from scipy.stats import norm

    t = np.asarray([x for x in t_trials if np.isfinite(x)], dtype=float)
    n = int(n_eff or len(t))
    sd = max(1.0, float(np.std(t, ddof=1))) if len(t) > 1 else 1.0
    thr = sd * expected_max_z(n)
    return {"n_trials": n, "t_star": thr, "margin": float(t_best - thr), "p_deflated": float(norm.sf(t_best - thr))}


def deflated_sharpe(daily: np.ndarray, sr_trials, n_eff: int | None = None) -> dict:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014) of a daily series (e.g. -loss difference), per-day units."""
    from scipy.stats import kurtosis, norm, skew

    x = np.asarray(daily, dtype=float)
    x = x[np.isfinite(x)]
    T = len(x)
    sr = float(x.mean() / x.std(ddof=1)) if T > 2 and x.std(ddof=1) > 0 else float("nan")
    s = np.asarray([v for v in sr_trials if np.isfinite(v)], dtype=float)
    n = int(n_eff or len(s))
    v = float(np.var(s, ddof=1)) if len(s) > 1 else 1.0 / max(T, 1)
    sr0 = math.sqrt(max(v, 0.0)) * expected_max_z(n)
    g3, g4 = float(skew(x)), float(kurtosis(x, fisher=False))
    den = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr * sr, 1e-12))
    z = (sr - sr0) * math.sqrt(max(T - 1, 1)) / den
    return {"sr": sr, "sr0": sr0, "n_trials": n, "dsr": float(norm.cdf(z)), "T": T}


# ------------------------------------------------------------------ complexity budget


def budget_iut(p_vs_nnxq: float, p_vs_linear: float) -> float:
    """Intersection-union p of 'beats NNX-Q AND beats the linear quantile model' (both one-sided)."""
    return float(max(p_vs_nnxq, p_vs_linear))


# ------------------------------------------------------------------ LORD++ (online FDR across generations)


def gamma_seq(n: int = 10_000) -> np.ndarray:
    """Javanmard & Montanari (2018) gamma_j proportional to log(max(j, 2)) / (j exp(sqrt(log j))), normalised to sum 1."""
    j = np.arange(1, n + 1, dtype=float)
    g = np.log(np.maximum(j, 2.0)) / (j * np.exp(np.sqrt(np.log(j))))
    return g / g.sum()


def lord_pp(pvals, q: float = 0.05, w0: float | None = None) -> tuple[list[float], list[bool]]:
    """LORD++ test levels and rejections for p-values in stream order (Ramdas, Yang, Wainwright & Jordan 2017):
    alpha_t = gamma_t W0 + (q - W0) gamma_{t - tau_1} + q sum_{j >= 2} gamma_{t - tau_j}."""
    w0 = q / 2 if w0 is None else w0
    if not 0 < w0 <= q:
        raise ValueError("need 0 < W0 <= q")
    p = [float(x) for x in pvals]
    g = gamma_seq(max(10_000, len(p) + 1))
    taus: list[int] = []
    alphas, rej = [], []
    for t in range(1, len(p) + 1):
        a = g[t - 1] * w0
        if taus:
            a += (q - w0) * g[t - taus[0] - 1]
            a += q * sum(g[t - tj - 1] for tj in taus[1:])
        r = p[t - 1] <= a
        alphas.append(float(a))
        rej.append(bool(r))
        if r:
            taus.append(t)
    return alphas, rej


class FDRStream:
    """Append-only LORD++ stream of NNE confirm p-values (one per registered hypothesis, registration order)."""

    def __init__(self, path: Path, q: float = 0.05) -> None:
        self.path, self.q = Path(path), q

    def _rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def register(self, ids: list[str], generation: int) -> None:
        known = {r["id"] for r in self._rows() if r["ev"] == "register"}
        dup = [i for i in ids if i in known]
        if dup or len(set(ids)) != len(ids):
            raise ValueError(f"already registered or repeated: {dup or ids}")
        for i in ids:
            self._append({"ev": "register", "id": i, "generation": int(generation), "ts": _now()})

    def next_untested(self) -> str | None:
        done = {r["id"] for r in self._rows() if r["ev"] == "test"}
        for r in self._rows():
            if r["ev"] == "register" and r["id"] not in done:
                return r["id"]
        return None

    def test(self, hid: str, p: float) -> dict:
        if not (0.0 <= p <= 1.0):
            raise ValueError("p must be in [0, 1]")
        nxt = self.next_untested()
        if hid != nxt:
            raise ValueError(f"stream order: next to test is {nxt}, not {hid}")
        rows = self._rows()
        order = [r["id"] for r in rows if r["ev"] == "register"]
        tested = {r["id"]: r["p"] for r in rows if r["ev"] == "test"}
        prior = [tested[i] for i in order if i in tested]
        alphas, rej = lord_pp(prior + [p], self.q)
        ev = {"ev": "test", "id": hid, "p": float(p), "alpha_t": alphas[-1], "reject": rej[-1], "ts": _now()}
        self._append(ev)
        return ev

    def _append(self, ev: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(ev) + "\n")


# ------------------------------------------------------------------ Thresholdout (reusable holdout)


class Thresholdout:
    """Reusable holdout (Dwork, Feldman, Hardt, Pitassi, Reingold & Roth 2015) for NNE model-selection feedback.

    A query is a relative score difference in PERCENT of the reference loss (e.g. 100 x (QS_candidate - QS_NNXQ) / QS_NNXQ,
    daily-mean based), computed once on the training side (in-sample purged CV) and once on clean_holdout by the caller.
    Values are clipped to [-clip, clip]. If |holdout - train| <= T + gamma + eta the TRAIN value is released (no budget
    spent); otherwise holdout + Laplace(sigma), rounded to `grain`, and one unit of the generation's budget is spent.
    Once the generation's budget or query cap is exhausted, nothing more is released (None). The state file is sealed:
    only the Thresholdout code reads it; generators see the released values only (public log)."""

    def __init__(self, path: Path, public_log: Path | None = None) -> None:
        self.path = Path(path)
        self.public_log = public_log
        self.s = json.loads(self.path.read_text(encoding="utf-8"))
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = self.s["rng_state"]

    @classmethod
    def init(cls, path: Path, *, seed: int, T: float = 0.30, sigma: float = 0.08, budget_per_gen: int = 8,
             queries_per_gen: int = 30, clip: float = 5.0, grain: float = 0.05, max_generations: int = 6,
             public_log: Path | None = None) -> Thresholdout:
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"{path} exists: the NNE Thresholdout state is created once")
        rng = np.random.default_rng(seed)
        s = {"created": _now(), "seed": int(seed), "T": T, "sigma": sigma, "budget_per_gen": int(budget_per_gen),
             "queries_per_gen": int(queries_per_gen), "clip": clip, "grain": grain, "max_generations": int(max_generations),
             "gen": {}, "gamma": float(rng.laplace(0.0, 2 * sigma)), "rng_state": rng.bit_generator.state}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(s), encoding="utf-8")
        return cls(path, public_log)

    def _g(self, generation: int) -> dict:
        if generation < 1 or generation > self.s["max_generations"]:
            raise HoldoutSealed(f"generation {generation} outside 1..{self.s['max_generations']}")
        return self.s["gen"].setdefault(str(generation), {"budget_left": self.s["budget_per_gen"], "queries": 0})

    def exhausted(self, generation: int) -> bool:
        g = self._g(generation)
        return g["budget_left"] < 1 or g["queries"] >= self.s["queries_per_gen"]

    def query(self, qid: str, generation: int, train_value: float, holdout_value: float) -> float | None:
        if self.exhausted(generation):
            return None
        g = self._g(generation)
        c, sig = self.s["clip"], self.s["sigma"]
        tv = min(max(float(train_value), -c), c)
        hv = min(max(float(holdout_value), -c), c)
        eta = float(self.rng.laplace(0.0, 4 * sig))
        over = abs(hv - tv) > self.s["T"] + self.s["gamma"] + eta
        if over:
            out = hv + float(self.rng.laplace(0.0, sig))
            g["budget_left"] -= 1
            self.s["gamma"] = float(self.rng.laplace(0.0, 2 * sig))
        else:
            out = tv
        g["queries"] += 1
        grain = self.s["grain"]
        released = round(round(min(max(out, -c), c) / grain) * grain, 4)
        self.s["rng_state"] = self.rng.bit_generator.state
        self.path.write_text(json.dumps(self.s), encoding="utf-8")
        if self.public_log is not None:
            Path(self.public_log).parent.mkdir(parents=True, exist_ok=True)
            with Path(self.public_log).open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"qid": qid, "generation": generation, "released_pct": released,
                                    "budget_left": g["budget_left"], "queries": g["queries"], "ts": _now()}) + "\n")
        return released


# ------------------------------------------------------------------ forward window


def forward_window(registered: date, horizon_h: int) -> tuple[date, date]:
    """Forward test window of a frozen winner: from the day after registration for 60 days (1 h / 4 h) or 90 days (24 h)."""
    start = registered + timedelta(days=1)
    return start, start + timedelta(days=90 if horizon_h >= 24 else 60)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
