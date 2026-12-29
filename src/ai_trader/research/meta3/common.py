"""Pinned inputs (git revisions), the sample rule and small statistics for META3."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "meta3"

REV = "584b1531d15f2b7a7803c682f352f30d521c3a9b"  # origin/main when META3 read the record (LEADS2 forward ledger; results file unchanged since ba09f6e)
REV_BEFORE = "f9db8d80138fcf4bdfd704379fd3da534d2abaa7"  # parent of f54827f, the first registration of 2026-12-29
DAY_START = "2026-12-29T00:00:00+00:00"
PROC_STAMP = "2026-12-29T12:00:00+00:00"  # H-PROC-1..4 sample: first results row at or after this stamp
META2_ROWS = 3736  # rows in research/hypotheses_results.jsonl at META2's ed2b87e (META2's sample ends here)
META2_RATIO = 2.6  # META2 D-META2-7: mean prior 0.147 / strict hit rate 0.056 on S_new

RX_KEY = re.compile(r"^  ([A-Z][A-Za-z0-9]*-[^:\s]+):\s*$")


def git_show(path: str, rev: str = REV) -> str:
    out = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, check=True)
    return out.stdout.decode("utf-8")


def rows_at(rev: str = REV) -> list[dict]:
    return [json.loads(x) for x in git_show("research/hypotheses_results.jsonl", rev).splitlines() if x.strip()]


def registry_keys(text: str) -> list[str]:
    """Top-level hypothesis keys of research/hypotheses.yaml, in file order (no YAML parse)."""
    return [m.group(1) for line in text.splitlines() if (m := RX_KEY.match(line))]


def registry_at(rev: str = REV) -> tuple[dict, list[str]]:
    import yaml

    text = git_show("research/hypotheses.yaml", rev)
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    reg = yaml.load(text, Loader=loader)["hypotheses"]
    return reg, list(reg.keys())


def first_ts(rows: list[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in rows:
        out.setdefault(r["id"], r["ts"])
    return out


def sample_ids(rows: list[dict], start: str = DAY_START, stop: str = PROC_STAMP) -> list[str]:
    """Ids whose FIRST results row has start <= ts < stop (ISO strings in UTC compare lexically).

    The stop is the PROC stamp: ids first resolved at or after it belong to H-PROC-1..4 and are never used here."""
    return [h for h, t in first_ts(rows).items() if start <= t < stop]


def segments(rows: list[dict], hid: str) -> dict[str, dict]:
    """Latest row per segment for one id (META's resolution rule: the last row per (id, segment) wins)."""
    out: dict[str, dict] = {}
    for r in rows:
        if r["id"] == hid:
            out[r["segment"]] = r
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def poisson_binomial_pmf(ps: list[float]) -> np.ndarray:
    """Exact distribution of the number of successes of independent Bernoulli(p_i)."""
    pmf = np.zeros(len(ps) + 1)
    pmf[0] = 1.0
    for p in ps:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= 1 - p
    return pmf


def p_at_most(k: int, ps: list[float]) -> float:
    """P(S <= k) under the priors taken at face value (descriptive; not a registered test)."""
    return float(poisson_binomial_pmf(ps)[: k + 1].sum())


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x
