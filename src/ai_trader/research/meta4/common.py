"""Pinned inputs (git revisions), the META4 sample rule, outcome coding and small exact statistics.

Everything is read from git objects, never from the working tree (whose shared files carry other agents' lines)."""

from __future__ import annotations

import json
import math
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "meta4"

REV = "93db090ecc63c7a7da940385a9a961097ef2a336"  # origin/main when META4 started (PIPELINE: CRYSESS done; META4 running)
REV_META3 = "584b1531d15f2b7a7803c682f352f30d521c3a9b"  # META3's pinned record (its evidence snapshot)
REV_V3 = "7818fac98eeb81af868d2a6f0157f92e53639a72"  # PIPELINE: META3 done, charter v3 adopted (2026-12-29 05:58 UTC)
T_META3 = "2026-12-29T05:39:39+00:00"  # commit time of REV_META3 (the diary / process window starts here)
T_END = "2026-12-30T06:16:06+00:00"  # META4 start (REV's PIPELINE stamp); diary entries after it are not read
SEED = 20261230
B_BOOT = 4000
B_MC = 100_000

RX_KEY = re.compile(r"^  ([A-Za-z][A-Za-z0-9]*-[^:\s]+):\s*$")
RX_BLOCK = re.compile(r"^  # Block (\S+)")
SEG_IS, SEG_HO = "llm_in_sample", "clean_holdout"


def git_show(path: str, rev: str = REV) -> str:
    out = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, check=True)
    return out.stdout.decode("utf-8")


@lru_cache(maxsize=4)
def rows_at(rev: str = REV) -> tuple[dict, ...]:
    return tuple(json.loads(x) for x in git_show("research/hypotheses_results.jsonl", rev).splitlines() if x.strip())


def registry_keys(text: str) -> list[str]:
    return [m.group(1) for line in text.splitlines() if (m := RX_KEY.match(line))]


def block_of(text: str) -> dict[str, str]:
    """Registry key -> the name of the latest '# Block NAME' header above it (trailing ':' / ',' stripped)."""
    out, cur = {}, None
    for line in text.splitlines():
        if b := RX_BLOCK.match(line):
            cur = b.group(1).rstrip(":,")
        elif k := RX_KEY.match(line):
            out[k.group(1)] = cur
    return out


@lru_cache(maxsize=4)
def registry_at(rev: str = REV) -> tuple[dict, list[str], dict[str, str]]:
    import yaml

    text = git_show("research/hypotheses.yaml", rev)
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    reg = yaml.load(text, Loader=loader)["hypotheses"]
    return reg, registry_keys(text), block_of(text)


@lru_cache(maxsize=4)
def keys_at(rev: str) -> frozenset[str]:
    return frozenset(registry_keys(git_show("research/hypotheses.yaml", rev)))


def first_ts(rows) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in rows:
        out.setdefault(r["id"], r["ts"])
    return out


def segments(rows, hid: str) -> dict[str, dict]:
    """Latest row per segment (META's resolution rule)."""
    out: dict[str, dict] = {}
    for r in rows:
        if r["id"] == hid:
            out[r["segment"]] = r
    return out


def sample(rows, keys_order: list[str], keys_before: frozenset[str]) -> list[str]:
    """META4 sample rule: registry keys absent at META3's snapshot, in registry order, with >= 1 results row at REV."""
    have = {r["id"] for r in rows}
    return [h for h in keys_order if h not in keys_before and h in have]


def not_run(seg: dict[str, dict]) -> bool:
    """Excluded from every denominator: a row says run false, gated true or void true."""
    for r in seg.values():
        m = r.get("metrics") or {}
        if m.get("run") is False or m.get("gated") is True or m.get("void") is True:
            return True
    return False


def overall_of(seg: dict[str, dict]) -> str | None:
    for s in (SEG_HO, SEG_IS):
        m = (seg.get(s) or {}).get("metrics") or {}
        for k in ("overall", "verdict_overall"):
            v = m.get(k)
            if isinstance(v, str) and v.split() and v.split()[0] in ("supports", "contradicts", "inconclusive"):
                return v.split()[0]
    return None


def layout_of(seg: dict[str, dict]) -> str:
    is_v, ho_v = (seg.get(SEG_IS) or {}).get("verdict"), (seg.get(SEG_HO) or {}).get("verdict")
    if is_v and ho_v:
        return "two"
    if ho_v:
        return "ho_only"
    if is_v:
        return "is_only"
    return "none"


def strict_of(seg: dict[str, dict]) -> bool | None:
    """META3's strict rule. Two segments: IS and HO both support and the recorded overall (if any) is not something
    else. Clean-holdout only (internal Part A / Part B split or a forward read): the HO row supports. Else undefined."""
    lay = layout_of(seg)
    if lay == "two":
        ok = seg[SEG_IS]["verdict"] == "supports" and seg[SEG_HO]["verdict"] == "supports"
        ov = overall_of(seg)
        return bool(ok and (ov is None or ov == "supports"))
    if lay == "ho_only":
        return seg[SEG_HO]["verdict"] == "supports"
    return None


def deciding_verdict(seg: dict[str, dict]) -> str | None:
    """Two segments: the recorded overall if any, else contradicts iff a segment contradicts, supports iff both
    support, inconclusive otherwise. Clean-holdout only: the HO verdict."""
    lay = layout_of(seg)
    if lay == "two":
        ov = overall_of(seg)
        if ov is None:
            vs = (seg[SEG_IS]["verdict"], seg[SEG_HO]["verdict"])
            ov = "contradicts" if "contradicts" in vs else ("supports" if vs == ("supports", "supports") else "inconclusive")
        return ov
    if lay == "ho_only":
        return seg[SEG_HO]["verdict"]
    return None


def decisive_dummy(v: str | None) -> bool | None:
    return None if v is None else v in ("supports", "contradicts")


# ------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def poisson_binomial_pmf(ps) -> np.ndarray:
    pmf = np.zeros(len(ps) + 1)
    pmf[0] = 1.0
    for p in ps:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= 1 - p
    return pmf


def pb_tails(k: int, ps) -> tuple[float, float]:
    """(P(S <= k), P(S >= k)) for S = sum of independent Bernoulli(p_i)."""
    pmf = poisson_binomial_pmf([float(p) for p in ps])
    return float(pmf[: k + 1].sum()), float(pmf[k:].sum())


def binom_tails(k: int, n: int, p: float) -> tuple[float, float]:
    """(P(X <= k), P(X >= k)) for X ~ Binomial(n, p)."""
    from scipy.stats import binom

    return float(binom.cdf(k, n, p)), float(binom.sf(k - 1, n, p))


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def auc(score, y) -> float:
    """Mann-Whitney AUC (ties count 1/2); nan if a class is empty."""
    s, yy = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = s[yy], s[~yy]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def cluster_boot(clusters, stat, B: int = B_BOOT, seed: int = SEED) -> np.ndarray:
    """Programme-cluster bootstrap: resample whole clusters with replacement; stat(index array) -> float."""
    cl = np.asarray(clusters)
    uniq = np.unique(cl)
    idx_by = {c: np.where(cl == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        ii = np.concatenate([idx_by[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
        try:
            out[b] = stat(ii)
        except (ValueError, ZeroDivisionError, FloatingPointError):
            out[b] = np.nan
    return out


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [clean(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def dump(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(clean(obj), indent=1), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))
