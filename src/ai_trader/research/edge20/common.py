"""EDGE20 shared pieces (IDEATION-20 2026-12-30i, commit d560ecc, programme 8 EDGE20; charter v4): constants, the sign-flip
(block label-swap) randomisation test, its real-noise calibration helpers, guarded writes, the RB-1 gate and the captured appends.

Ids: D-EDGE20-P (premise, descriptive), D-CLUSBLOCK (exact check, descriptive: which spec A entries each same-bet clause blocks),
OVL-CLUSCAP-WS16 (overlay, prior 0.03: spec A's 3-slot book with a cluster same-bet cap instead of the sector-label one),
OVL-TSTOP72-WS16 (overlay, prior 0.03: spec A with the desk's 72 h time stop vs the signal exit, identical entries) and, where the
premise's holdout power is below 0.5, their IP-1 later reads.

Inputs are read-only: data/research/casclong/bn1h (+ refresh) through STOPBN's frozen stream (stopbn.data.bn_stream), walked by
TSTOP's frozen constant-stop walk (tstop.core.walk_symbol = gateaud.cap.Stepper) and EDGE19's frozen arm walk (edge19.stop.walk_arm
= agent.trend_sleeves.walk) for RB-1; CLUSX's frozen clusters (data/research/clusx/clusters_bn1h.json via clusx.frozen, never
rebuilt); the live effective sector labels (redata.sect.effective_labels on config/sectors.yaml); stored parent outputs
data/research/tstop/res_bn.json and data/research/edge19/res.json for RB-1. Frozen / pinned code is imported, never edited.
Derived data go to data/research/edge20/ (guarded, < 20 MB). Nothing is downloaded or deleted; no lake write; config/, crates/,
desk loops, the engine, gates, the live time stops and the stop cap are read at most. Principle 1: no LLM decision is evaluated
(72 h is the desk's modal plan parameter, used as a fixed mechanical rule on spec A).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.edge19 import common as E19

jsonable = E19.jsonable
sha_file = E19.sha_file
src_sha = E19.src_sha
holm = E19.holm
sidak = E19.sidak
origin_text = E19.origin_text

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "edge20"
CAP = OUT / "append"
VERSION = "edge20.v1"
PROGRAMME = "EDGE20"
SEED = 20270120
DAY = 86_400_000
H1 = 3_600_000
H4 = 4 * H1


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def iso(t: int | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(int(t) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


CUT = ms(2026, 7, 1)
BN_END = ms(2026, 12, 28)                       # bn1h grid end (STOPBN): bars opening before 2026-12-28
ERAS = {"E1": (ms(2021, 1, 1), ms(2023, 1, 1)), "E2": (ms(2023, 1, 1), ms(2024, 7, 1)), "E3": (ms(2024, 7, 1), CUT), "HO": (CUT, BN_END)}
SEGS = ("E1", "E2", "E3", "HO")
TS_IS = ("E1", "E2", "E3")                      # OVL-TSTOP72-WS16: three IS eras (ideation)
CC_IS = ("E2", "E3")                            # OVL-CLUSCAP-WS16: 2023-24H1 and 2024H2-26H1 (ideation); E1 descriptive
K = 4.0                                         # the stream's constant stop multiple (STOPBN / TSTOP / EDGE19 k 4.0 arm)
BN_START = ms(2020, 1, 1)                       # TSTOP's walk start (one continuous walk per symbol)
TS_H = 72.0                                     # the desk's modal plan time stop (DCHK20: 72 h on 13 trend intents)
ARM_H = (24.0, 120.0)                           # arms (ideation's MEC-TSTOP-TRUTH arms)
ARM_H_POSTHOC = (1200.0,)                       # labelled post hoc arm: about TSTOP's winners' q90 hold (seen), a backstop
SLOTS = 3                                       # live max_open_positions (config/risk.yaml live_small)
BOOK_START = ms(2021, 1, 1)                     # first frozen cluster origin; the book starts flat here
BLOCK_D = 30                                    # calendar-day blocks from each era's start (EDGE19's registered block)
N_FLIP = 10_000
TS_EFFECT_CONTRA = -0.10                        # pre-stated effect for IP-1 power (contradiction side): -0.10 R per trade (half of E1's spec A mean R)
TS_EFFECT_SEEN = -0.50                          # context only (not the pre-stated effect): a cost of the size TSTOP's SEEN winner share implies
TS_EFFECT_PASS = 0.02                           # pre-stated effect for IP-1 power (H1 side): +0.02 R per trade (EDGE19's)
CC_EFFECT = 0.02                                # pre-stated effect for IP-1 power: +0.02 R per book trade, carried by the cluster book's own trades
PART = "lab"                                    # CLUSTR's OSA-CLUS-SECT clusters (labelled coins, cut to the labels' within-pair count)
PART_ARM = "all"                                # arm: every coin at MEC-CLUS-UNMAP's per-coin budget
RB1_TSTOP = {"E1": 166, "E2": 127, "E3": 172, "HO": 51}

FAMILY = {"D-EDGE20-P": "DESKAUD", "D-CLUSBLOCK": "DESKAUD", "OVL-CLUSCAP-WS16": "TRISK", "OVL-TSTOP72-WS16": "TRISK",
          "OVL-CLUSCAP-WS16-L": "TRISK", "OVL-TSTOP72-WS16-L": "TRISK"}
LEDGER = {"DESKAUD": "FORECAST", "TRISK": "TREND_OVERLAY"}
PRIOR = {"OVL-CLUSCAP-WS16": 0.03, "OVL-TSTOP72-WS16": 0.03, "OVL-CLUSCAP-WS16-L": 0.03, "OVL-TSTOP72-WS16-L": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ blocks and the sign-flip test (pure, unit-tested)
def block_ids(entry_ms: np.ndarray, lo_ms: int, L: int = BLOCK_D) -> np.ndarray:
    """Calendar-day block of each entry, counted from the era start lo_ms (block 0 = the first L days)."""
    return ((np.asarray(entry_ms, dtype=np.int64) // DAY - int(lo_ms) // DAY) // int(L)).astype(np.int64)


def block_diffs(blk0: np.ndarray, r0: np.ndarray, blk1: np.ndarray, r1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per block present in either arm: (block id, sum R arm 1 - sum R arm 0, trade count arm 0 + arm 1)."""
    u = np.unique(np.r_[blk0, blk1]).astype(np.int64)
    i0, i1 = np.searchsorted(u, blk0), np.searchsorted(u, blk1)
    d = np.bincount(i1, weights=r1, minlength=len(u)) - np.bincount(i0, weights=r0, minlength=len(u))
    n = np.bincount(i0, minlength=len(u)) + np.bincount(i1, minlength=len(u))
    return u, d.astype(float), n.astype(float)


def flip_test(d: np.ndarray, denom: float, rng, n_flip: int = N_FLIP, alpha: float = 0.05) -> dict:
    """Block label-swap randomisation test of D = sum(d) / denom, d = per-block (arm 1 - arm 0) sums. Exchanging the two arms'
    labels inside a block flips the sign of its d; p_hi = P(D* >= D), p_lo = P(D* <= D) over n_flip random swaps (+1 rule).
    pass iff D > 0 and p_hi < alpha; contra iff D < 0 and p_lo < alpha."""
    d = np.asarray(d, float)
    G = len(d)
    if G == 0 or denom <= 0:
        return {"D": None, "p_hi": None, "p_lo": None, "blocks": int(G), "pass": False, "contra": False}
    D = float(d.sum() / denom)
    sg = np.where(rng.random((n_flip, G)) < 0.5, -1.0, 1.0)
    Dn = (sg @ d) / denom
    tol = 1e-12 * max(1.0, abs(D))
    p_hi = float((1 + np.sum(Dn >= D - tol)) / (n_flip + 1))
    p_lo = float((1 + np.sum(Dn <= D + tol)) / (n_flip + 1))
    return {"D": D, "p_hi": p_hi, "p_lo": p_lo, "null_sd": float(np.std(Dn, ddof=1)), "null_q05": float(np.percentile(Dn, 5)),
            "null_q95": float(np.percentile(Dn, 95)), "blocks": int(G), "alpha": alpha,
            "pass": bool(D > 0 and p_hi < alpha), "contra": bool(D < 0 and p_lo < alpha)}


def verdicts(cells: dict, is_eras: tuple[str, ...]) -> dict:
    """IS supports iff every IS era passes; contradicts iff some IS era contradicts; HO supports iff IS supports and HO passes;
    HO contradicts iff HO contradicts; inconclusive otherwise."""
    if all((cells.get(e) or {}).get("pass") for e in is_eras):
        v_is = "supports"
    elif any((cells.get(e) or {}).get("contra") for e in is_eras):
        v_is = "contradicts"
    else:
        v_is = "inconclusive"
    h = cells.get("HO") or {}
    v_ho = "supports" if (v_is == "supports" and h.get("pass")) else ("contradicts" if h.get("contra") else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def boot_worlds(d: np.ndarray, n: np.ndarray, n_world: int, rng, shift_per_trade: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Real-noise null worlds for a block-sum statistic: the G real block sums d (already centred so that the population mean per
    trade is 0) resampled with replacement as whole blocks, with their trade counts n; optionally + shift_per_trade x the block's
    trade count (power). Returns (n_world, G) block sums and (n_world, G) block weights (trade counts)."""
    G = len(d)
    idx = rng.integers(0, G, size=(n_world, G))
    return d[idx] + shift_per_trade * n[idx], n[idx].astype(float)


def boot_t(d: np.ndarray, w: np.ndarray, rng, B: int = 1999, alpha: float = 0.05) -> dict:
    """Registered reading (premise amendment 1): studentized block bootstrap of the ratio D = sum(d) / sum(w) over G blocks
    (d = per-block arm 1 - arm 0 sums; w = per-block weights: trade counts for a per-trade mean, calendar days for a per-day rate).
    se = sqrt(G / (G - 1) sum z^2) / sum(w) with z = d - D w (linearised ratio, CR1); t = D / se. Null draws: the centred blocks
    d - D w resampled with replacement (B draws), t* = D* / se*. p_hi = P(t* >= t), p_lo = P(t* <= t) (+1 rule).
    pass iff D > 0 and p_hi < alpha; contra iff D < 0 and p_lo < alpha."""
    d, w = np.asarray(d, float), np.asarray(w, float)
    G = len(d)
    if G < 3 or w.sum() <= 0:
        return {"D": None, "t": None, "p_hi": None, "p_lo": None, "blocks": int(G), "pass": False, "contra": False}
    D = float(d.sum() / w.sum())
    z = d - D * w
    se = float(np.sqrt(G / (G - 1) * (z @ z)) / w.sum())
    t = D / se if se > 0 else (np.inf if D > 0 else -np.inf if D < 0 else 0.0)
    idx = rng.integers(0, G, size=(B, G))
    dc, wc = z[idx], w[idx]
    sw = wc.sum(1)
    Ds = dc.sum(1) / sw
    zs = dc - Ds[:, None] * wc
    ses = np.sqrt(G / (G - 1) * (zs * zs).sum(1)) / sw
    with np.errstate(divide="ignore", invalid="ignore"):
        ts = np.where(ses > 0, Ds / ses, 0.0)
    p_hi = float((1 + np.sum(ts >= t)) / (B + 1))
    p_lo = float((1 + np.sum(ts <= t)) / (B + 1))
    return {"D": D, "se": se, "t": float(t), "p_hi": p_hi, "p_lo": p_lo, "blocks": int(G), "B": int(B), "alpha": alpha,
            "pass": bool(D > 0 and p_hi < alpha), "contra": bool(D < 0 and p_lo < alpha)}


ALPHA_GRID = (0.05, 0.04, 0.03, 0.025, 0.02, 0.015, 0.01, 0.005)


def calib_p(W: np.ndarray, Wn: np.ndarray, rng, reading: str = "boot_t", n_draw: int = 999) -> np.ndarray:
    """(n_world, 3) array of (D, p_hi, p_lo) of a reading over null worlds (rows of W = block sums, Wn = block weights). reading
    'flip' is the ideation's block label-swap test (denominator = sum of weights), 'boot_t' the studentized block bootstrap."""
    out = np.full((len(W), 3), np.nan)
    for i, (w, q) in enumerate(zip(W, Wn, strict=True)):
        r = flip_test(w, float(q.sum()), rng, n_draw) if reading == "flip" else boot_t(w, q, rng, n_draw)
        if r["D"] is not None:
            out[i] = (r["D"], r["p_hi"], r["p_lo"])
    return out


def rates(P: np.ndarray, alpha: float) -> dict:
    """False pass / contra rates at alpha from calib_p output (pass iff D > 0 and p_hi < alpha; contra iff D < 0 and p_lo < alpha)."""
    ok = np.isfinite(P[:, 0])
    n = max(int(len(P)), 1)
    return {"pass": float(np.sum(ok & (P[:, 0] > 0) & (P[:, 1] < alpha)) / n), "contra": float(np.sum(ok & (P[:, 0] < 0) & (P[:, 2] < alpha)) / n),
            "alpha": alpha, "n_world": int(len(P))}


def calibrated_alpha(Ps: list[np.ndarray], target: float = 0.05) -> float | None:
    """Premise amendment 1: the largest alpha on ALPHA_GRID at which every null in Ps has false pass AND false contra <= target;
    None when no grid alpha qualifies (the cell then cannot pass or contradict)."""
    for a in ALPHA_GRID:
        if all(rates(P, a)["pass"] <= target and rates(P, a)["contra"] <= target for P in Ps):
            return a
    return None


def t_stat(d: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise (D, t) of the block ratio D = sum(d) / sum(w) with the linearised CR1 se (z = d - D w; se = sqrt(G / (G - 1)
    sum z^2) / sum(w)); works on vectors (one row) and (n, G) matrices."""
    d2, w2 = np.atleast_2d(np.asarray(d, float)), np.atleast_2d(np.asarray(w, float))
    G = d2.shape[1]
    sw = w2.sum(1)
    D = d2.sum(1) / sw
    z = d2 - D[:, None] * w2
    se = np.sqrt(G / max(G - 1, 1) * (z * z).sum(1)) / sw
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, D / se, np.sign(D) * np.inf)
    return D, t


def design_thresholds(nulls: list[np.ndarray]) -> dict:
    """Premise amendment 1 (the registered reading): per era, hi = the largest q95 and lo = the smallest q05 of D over the era's
    real-noise null samples (each calibrated at <= 5 % false pass / contra by construction)."""
    return {"hi": float(max(np.nanpercentile(x, 95) for x in nulls)), "lo": float(min(np.nanpercentile(x, 5) for x in nulls)),
            "n": [int(np.isfinite(x).sum()) for x in nulls]}


def design_cell(D: float | None, nulls: list[np.ndarray], thr: dict) -> dict:
    """pass iff D > hi; contra iff D < lo; p_hi = the largest over the nulls of P(D_null >= D), p_lo likewise (+1 rule)."""
    if D is None or not np.isfinite(D):
        return {"D": None, "pass": False, "contra": False}
    ph = max(float((1 + np.sum(x[np.isfinite(x)] >= D)) / (np.isfinite(x).sum() + 1)) for x in nulls)
    pl = max(float((1 + np.sum(x[np.isfinite(x)] <= D)) / (np.isfinite(x).sum() + 1)) for x in nulls)
    return {"D": float(D), "hi": thr["hi"], "lo": thr["lo"], "p_hi": ph, "p_lo": pl, "pass": bool(D > thr["hi"]), "contra": bool(D < thr["lo"])}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/edge20" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/edge20/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed and the input files unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("EDGE20: premise.json missing (run the premise D-EDGE20-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"EDGE20: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"EDGE20: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("EDGE20",)) -> dict:
    """ai_trader.research.diary.entry, then the bytes it appended are captured (LF) for the commit on origin's blob."""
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
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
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


def ledger_root() -> Path:
    """Origin copies of the registry, results and trials for ledger counts, in a temp folder (not the repo)."""
    root = Path(os.environ.get("EDGE20_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "edge20_ledger_root"))
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-01") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())


def git_head(rev: str = "origin/main") -> str:
    return subprocess.run(["git", "rev-parse", rev], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
