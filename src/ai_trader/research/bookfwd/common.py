"""BOOKFWD shared pieces (IDEATION-14 2026-12-30c programme 6, charter v3): constants, guarded writes, the RB-1 gate, the
statistics of the two later reads and the captured appends to the shared files.

Ids: D-BOOKFWD-0 (premise outputs), AUD-V1CP-VOL-L and AUD-V1CP-CORR-L (forward audits read on or after 2027-07-01).

Measurement only. Inputs are read-only: the bookv1_prime forward producer's first-seen book marks
(data/research/bookv1_prime/forward/book_marks.jsonl, cycles.jsonl, status.json, entries.json), its frozen spec
(frozen_spec_v1cprime.json), the v1c history through bookv1.v1c.books (BOOKX stored streams) and IDEATION-13's
D-V1C-LKCAL output. Derived data go to data/research/bookfwd/ (guarded). Nothing is downloaded or deleted. bookv1 (spec,
forward, forward_prime, v1c, backtest), bookx, the producer loop, config/, crates/ and the lake are imported at most, never
edited; no process is started or stopped.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "bookfwd"
CAP = OUT / "append"
VERSION = "bookfwd.v1"
PROGRAMME = "BOOKFWD"
SEED = 20261307
N_BOOT = 2000
BLOCK = 10                                  # circular block bootstrap block length (days)
BLOCK_ARMS = (5, 20)

PRIME = ROOT / "data" / "research" / "bookv1_prime"
MARKS = PRIME / "forward" / "book_marks.jsonl"
FROZEN_PRIME = PRIME / "frozen_spec_v1cprime.json"
LKCAL = ROOT / "data" / "research" / "ideation13" / "D-V1C-LKCAL.json"

WINDOW = ("2027-01-04", "2027-06-26")       # book days, inclusive (174 calendar days)
N_WINDOW = 174
MIN_DAYS = 157                              # 90 % of the window; fewer finalised days -> data-failed (run false)
READ = datetime(2027, 7, 1, tzinfo=UTC)     # both reads refuse before 2027-07-01 00:00 UTC
TGT = 0.10                                  # bookv1.spec.TGT x sqrt(365): 10 % annual vol on calendar days
ANN = math.sqrt(365)
BAND = (0.8, 1.25)
CORR_BAR = 0.30
WORST = 0.10                                # arm: the worst 10 % of book days
FAMILY = {"D-BOOKFWD-0": "data_quality", "AUD-V1CP-VOL-L": "BOOKV1-AUD", "AUD-V1CP-CORR-L": "BOOKV1-AUD"}
PRIOR = {"AUD-V1CP-VOL-L": 0.233, "AUD-V1CP-CORR-L": 0.200}
IDS = ("AUD-V1CP-VOL-L", "AUD-V1CP-CORR-L")


def iso_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/bookfwd" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/bookfwd/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    from ai_trader.research.tftrait.common import jsonable as _j

    return _j(x)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def gate() -> dict:
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("BOOKFWD: premise.json missing (run the premise step D-BOOKFWD-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"BOOKFWD: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


# ============================================================================ reader and statistics (unit-tested)
def load_rows(path: Path = MARKS) -> list[dict]:
    """First-seen book rows: the first line per day wins (the producer appends each day once; a later duplicate is ignored)."""
    if not Path(path).exists():
        return []
    seen, out = set(), []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["day"] in seen:
            continue
        seen.add(r["day"])
        out.append(r)
    return sorted(out, key=lambda r: r["day"])


def window_rows(rows: list[dict], lo: str = WINDOW[0], hi: str = WINDOW[1]) -> list[dict]:
    return [r for r in rows if lo <= r["day"] <= hi]


def cbb_index(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap indices of length n (blocks of `block` consecutive days, wrapping)."""
    k = -(-n // block)
    starts = rng.integers(0, n, k)
    return ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]


def nw_var_mean(u: np.ndarray, lag: int | None = None) -> float:
    """Newey-West (Bartlett) long-run variance of the mean of u."""
    u = np.asarray(u, float) - np.mean(u)
    n = len(u)
    lag = int(math.floor(4 * (n / 100) ** (2 / 9))) if lag is None else lag
    s = float(np.dot(u, u) / n)
    for j in range(1, lag + 1):
        s += 2 * (1 - j / (lag + 1)) * float(np.dot(u[j:], u[:-j]) / n)
    return s / n


def vol_test(x, block: int = BLOCK, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """ratio = sd(x, ddof 1) x sqrt(365) / 10 %; circular block bootstrap 90 % interval [p05, p95]; HAC delta-method companion.
    Supports iff BAND[0] <= ratio <= BAND[1] and the interval lies inside the band; contradicts iff it lies wholly outside."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 20:
        return {"n": n, "ratio": None, "verdict": "inconclusive"}
    ratio = float(np.std(x, ddof=1) * ANN / TGT)
    rng = np.random.default_rng(seed)
    d = np.array([np.std(x[cbb_index(n, block, rng)], ddof=1) * ANN / TGT for _ in range(reps)])
    p05, p95 = float(np.percentile(d, 5)), float(np.percentile(d, 95))
    s2 = float(np.var(x, ddof=1))
    se_s2 = math.sqrt(nw_var_mean((x - x.mean()) ** 2))
    se_r = 0.5 * ratio * se_s2 / s2 if s2 > 0 else float("nan")
    ok = bool(BAND[0] <= ratio <= BAND[1] and BAND[0] <= p05 and p95 <= BAND[1])
    contra = bool(p95 < BAND[0] or p05 > BAND[1])
    return {"n": n, "ratio": ratio, "boot": {"p05": p05, "p95": p95, "block": block, "reps": reps}, "hac": {"se": se_r, "lo90": ratio - 1.6449 * se_r, "hi90": ratio + 1.6449 * se_r},
            "pass_": ok, "contra": contra, "verdict": "supports" if ok else "contradicts" if contra else "inconclusive"}


def corr_test(a, b, block: int = BLOCK, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """Pearson r with a paired circular block bootstrap and the Fisher companion; decisive ub95 = max(bootstrap p95, Fisher
    ub95), decisive lb95 = min(bootstrap p05, Fisher lb95). Supports iff decisive ub95 < 0.30; contradicts iff decisive
    lb95 > 0.30; inconclusive otherwise."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    if n < 20 or np.std(a) == 0 or np.std(b) == 0:
        return {"n": n, "r": None, "verdict": "inconclusive"}
    r = float(np.corrcoef(a, b)[0, 1])
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(reps):
        k = cbb_index(n, block, rng)
        if np.std(a[k]) > 0 and np.std(b[k]) > 0:
            d.append(np.corrcoef(a[k], b[k])[0, 1])
    d = np.asarray(d)
    z, se = math.atanh(max(min(r, 0.999999), -0.999999)), 1 / math.sqrt(n - 3)
    f_lb, f_ub = math.tanh(z - 1.6449 * se), math.tanh(z + 1.6449 * se)
    ub = max(float(np.percentile(d, 95)), f_ub)
    lb = min(float(np.percentile(d, 5)), f_lb)
    ok, contra = bool(ub < CORR_BAR), bool(lb > CORR_BAR)
    return {"n": n, "r": r, "boot": {"p05": float(np.percentile(d, 5)), "p95": float(np.percentile(d, 95)), "block": block, "reps": len(d)},
            "fisher": {"lb95": f_lb, "ub95": f_ub}, "decisive_ub95": ub, "decisive_lb95": lb, "pass_": ok, "contra": contra,
            "verdict": "supports" if ok else "contradicts" if contra else "inconclusive"}


def spearman(a, b) -> float | None:
    from scipy.stats import spearmanr

    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(spearmanr(a, b).statistic) if len(a) >= 5 else None


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("BOOKFWD",)) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with md.open("rb") as f:
        f.seek(s_md)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1 or b_md.startswith(b"# Diary"):
        raise RuntimeError("diary capture picked up another writer's bytes (or a new file header); stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
