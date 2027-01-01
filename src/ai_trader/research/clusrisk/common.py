"""CLUSRISK shared pieces (IDEATION-21 2027-01-01a, commit eb92584, programme CLUSRISK; charter v4): constants, the concurrent
pair census, the joint-stop indicator J, size-preserving placebo relabels (persistent and monthly), the joint-stop ratio and its
design null, the daily mark-to-market book series and ES5, guarded writes, the RB-1 gate and the captured appends.

Ids: D-CLUSRISK-P (premise, descriptive), MEC-CLUS-JOINTSTOP (mechanical, prior 0.26: do same-cluster spec A trades stop out
together?), OSA-CLUSRISK-BOOK (own structural vs alternative, prior 0.20: does the cluster clause thin the 3-slot book's loss
tail?) and, where the premise's holdout power is below 0.5, their IP-1 later reads.

Inputs are read-only: EDGE20's frozen stream and book (edge20.book: STOPBN's Binance universe-L stream walked by TSTOP's frozen
Stepper walk at k 4.0; edge20.book.candidates / run_book / Classes), CLUSX's frozen clusters (data/research/clusx/clusters_bn1h.json
via clusx.frozen._rows / cluster_at / same_bet, never rebuilt), the live effective sector labels (redata.sect.effective_labels),
stored parent outputs (data/research/edge20/*.json, data/research/clusx/res_alt.json) for RB-1. Frozen / pinned code is imported,
never edited. Derived data go to data/research/clusrisk/ (guarded, < 20 MB). Nothing is downloaded or deleted; no lake write;
config/, crates/ (at-risk included), desk loops, the engine and gates are read at most. Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.edge19 import common as E19
from ai_trader.research.edge20 import common as E20

jsonable = E19.jsonable
sha_file = E19.sha_file
holm = E19.holm
sidak = E19.sidak
origin_text = E19.origin_text
verdicts = E20.verdicts
block_ids = E20.block_ids
ms = E20.ms
iso = E20.iso

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "clusrisk"
CAP = OUT / "append"
VERSION = "clusrisk.v1"
PROGRAMME = "CLUSRISK"
SEED = 20270122
DAY, H1, H4 = E20.DAY, E20.H1, E20.H4
ERAS, SEGS, CUT, BN_END = E20.ERAS, E20.SEGS, E20.CUT, E20.BN_END
IS = ("E2", "E3")                               # ideation: 2023-24H1 and 2024H2-26H1; E1 descriptive; HO reported
BLOCK_D = E20.BLOCK_D                           # 30 calendar days
SLOTS = E20.SLOTS
BOOK_START = E20.BOOK_START                     # first frozen cluster origin (2021-01-01)
PART = "lab"                                    # EDGE20's registered partition (CLUSTR's OSA-CLUS-SECT clusters)
PART_ARM = "all"                                # arm: every bn1h coin at MEC-CLUS-UNMAP's per-coin budget

# MEC-CLUS-JOINTSTOP
WIN_H = 24.0                                    # 'stopped together': both stop exits within 24 h (ideation, TW-1)
WIN_ARMS = (12.0, 48.0)
RATIO_MIN = 1.5                                 # H1's floor on the ratio
N_DEN = 400                                     # placebo draws pooled into the comparator (budget-matched random pairs)
N_NULL = 1000                                   # placebo worlds per null structure
N_BOOT = 499                                    # nominal block bootstrap draws (the rule checked and not used)
N_NOMCHK = 300                                  # placebo worlds on which the nominal rule is checked
R_EFFECT = 2.0                                  # pre-stated true ratio for IP-1 power (arms 1.5 and 3.0 reported)
R_ARMS = (1.5, 3.0)
# OSA-CLUSRISK-BOOK
ES_Q = 0.05
N_PAIR = 500                                    # EDGE20's placebo pairs (cluster structure, monthly ids)
N_PAIR_SECTOR = 250                             # EDGE20's second structure (sector labels, monthly ids)
N_PAIR_PERS = 250                               # persistent-id cluster placebo pairs (this premise's addition)
N_SWAP = 2000                                   # the ideation's block label-swap companion
N_SWAPCHK = 200                                 # placebo pairs on which the swap companion is checked (999 swaps each)
ES_EFFECT = 0.10                                # pre-stated effect for IP-1 power: ES5 less negative by 0.10 R per day
ES_EFFECT_ARMS = (0.05, 0.20)
DIFF_DAYS_MIN = 0.10                            # drop rule (ideation): the books' open sets differ on < 10 % of days -> drop OSA

FAMILY = {"D-CLUSRISK-P": "DESKAUD", "MEC-CLUS-JOINTSTOP": "DESKAUD", "OSA-CLUSRISK-BOOK": "DESKAUD",
          "MEC-CLUS-JOINTSTOP-L": "DESKAUD", "OSA-CLUSRISK-BOOK-L": "DESKAUD"}
PRIOR = {"MEC-CLUS-JOINTSTOP": 0.26, "OSA-CLUSRISK-BOOK": 0.20, "MEC-CLUS-JOINTSTOP-L": 0.26, "OSA-CLUSRISK-BOOK-L": 0.20}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
INF = np.iinfo(np.int64).max


# ============================================================================ pairs and J (pure, unit-tested)
def concurrent_pairs(sym: np.ndarray, side: np.ndarray, entry: np.ndarray, exit_: np.ndarray) -> dict:
    """Every pair of trades of different symbols whose holding intervals [entry, exit) overlap (exit INF = open at the data end).
    Returns index arrays (a, b) with entry[a] <= entry[b], the pair time t = entry[b] (the later entry) and same = same direction."""
    entry, exit_ = np.asarray(entry, np.int64), np.asarray(exit_, np.int64)
    o = np.argsort(entry, kind="stable")
    e, x = entry[o], exit_[o]
    A, Bb = [], []
    for k in range(len(o)):
        hi = int(np.searchsorted(e, x[k], side="left"))          # later entries strictly before this trade's exit
        if hi > k + 1:
            js = np.arange(k + 1, hi)
            A.append(np.full(len(js), k))
            Bb.append(js)
    if not A:
        z = np.zeros(0, np.int64)
        return {"a": z, "b": z, "t": z, "same": np.zeros(0, bool)}
    a, b = o[np.concatenate(A)], o[np.concatenate(Bb)]
    keep = np.asarray(sym)[a] != np.asarray(sym)[b]
    a, b = a[keep], b[keep]
    return {"a": a, "b": b, "t": entry[b], "same": np.asarray(side)[a] == np.asarray(side)[b]}


def joint_stop(why: np.ndarray, exit_: np.ndarray, a: np.ndarray, b: np.ndarray, win_h: float = WIN_H) -> np.ndarray:
    """J = 1 iff both trades exit by their stop and the two exits are within win_h hours of each other."""
    st = np.asarray(why) == "stop"
    x = np.asarray(exit_, np.int64)
    both = st[a] & st[b]
    dt = np.abs(np.where(both, x[a], 0) - np.where(both, x[b], 0))
    return both & (dt <= int(round(win_h * H1)))


# ============================================================================ id tables and placebo relabels (pure, unit-tested)
def id_table(rows: list[dict], symbols: list[str], part: str) -> np.ndarray:
    """(origins, symbols) int codes of the cluster each universe coin sits in at each frozen origin (unique per origin); -1 when the
    coin is not in the partition (btc_beta, too short, unlabelled for 'lab'). Two coins share a code iff same_bet() is true."""
    T = np.full((len(rows), len(symbols)), -1, np.int64)
    for q, r in enumerate(rows):
        m = (r["parts"].get(part) or {}).get("members", {})
        bb = set(r["btc_beta"])
        codes: dict[str, int] = {}
        for j, s in enumerate(symbols):
            if s == "BTCUSDT" or s in bb or s not in m:
                continue
            T[q, j] = codes.setdefault(m[s], len(codes))
    return T


def label_table(T: np.ndarray, symbols: list[str], labels: dict[str, str]) -> np.ndarray:
    """Sector-label codes on the same eligible pool as T (eligible coins without a label get a unique code)."""
    L = np.full(T.shape, -1, np.int64)
    names = sorted({v for v in labels.values() if v})
    code = {v: i for i, v in enumerate(names)}
    for q in range(T.shape[0]):
        for j, s in enumerate(symbols):
            if T[q, j] >= 0:
                L[q, j] = code[labels[s]] if labels.get(s) in code else len(names) + j
    return L


def relabel(T: np.ndarray, rng, persistent: bool = True) -> np.ndarray:
    """A size-preserving random partition of each origin's eligible pool: the pool's real codes are re-assigned to its coins in a
    random order. persistent: one random key per coin for all origins (a coin pair that is placed together stays together while
    the pool and the real structure are stable: the real clusters' month-to-month persistence is kept); else a fresh permutation
    per origin (EDGE20's Classes.permuted)."""
    P = np.full(T.shape, -1, np.int64)
    key = rng.random(T.shape[1])
    for q in range(T.shape[0]):
        pool = np.flatnonzero(T[q] >= 0)
        if len(pool) == 0:
            continue
        order = pool[np.argsort(key[pool] if persistent else rng.random(len(pool)), kind="stable")]
        P[q, order] = T[q, pool]
    return P


def rename(T: np.ndarray, rng) -> np.ndarray:
    """Premise amendment 1: a random renaming of the universe's coins applied to the whole code table (coin s takes coin sigma(s)'s
    codes at every origin). The real structure (sizes, persistence, concentration on few coin pairs) is kept exactly; only which
    coins carry it is random. Pairs are still restricted to the real eligible pool by the caller."""
    return T[:, rng.permutation(T.shape[1])]


def same_code(C_: np.ndarray, q: np.ndarray, a_sym: np.ndarray, b_sym: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(eligible, same) per pair under a code table: both coins in the pool at the pair's origin; same code."""
    ca, cb = C_[q, a_sym], C_[q, b_sym]
    el = (ca >= 0) & (cb >= 0)
    return el, el & (ca == cb)


def ratio(J: np.ndarray, same: np.ndarray, pbar: float) -> tuple[float | None, int, int]:
    """(P(J | same) / pbar, n same, J among same); None when no same pair exists or pbar is 0."""
    n = int(same.sum())
    x = int((J & same).sum())
    if n == 0 or not pbar > 0:
        return None, n, x
    return float(x / n / pbar), n, x


def ratio_cell(rho: float | None, n: int, nulls: list[np.ndarray]) -> dict:
    """Registered rule: hi / lo = the largest q95 / smallest q05 of the null ratios over the null structures; calibrated lower /
    upper bound = rho / hi, rho / lo. pass iff rho > 1.5 and lower > 1 (rho > max(1.5, hi)); contra iff upper < 1 (rho < lo);
    p_hi / p_lo = the largest over the nulls of P(null >= rho) / P(null <= rho) (+1 rule)."""
    nz = [x[np.isfinite(x)] for x in nulls]
    hi = float(max(np.percentile(x, 95) for x in nz)) if all(len(x) for x in nz) else float("inf")
    lo = float(min(np.percentile(x, 5) for x in nz)) if all(len(x) for x in nz) else 0.0
    if rho is None:
        return {"rho": None, "n_same": n, "hi": hi, "lo": lo, "pass": False, "contra": False}
    ph = max(float((1 + np.sum(x >= rho)) / (len(x) + 1)) for x in nz)
    pl = max(float((1 + np.sum(x <= rho)) / (len(x) + 1)) for x in nz)
    return {"rho": float(rho), "n_same": n, "hi": hi, "lo": lo, "lb_cal": float(rho / hi) if hi > 0 else None,
            "ub_cal": float(rho / lo) if lo > 0 else None, "p_hi": ph, "p_lo": pl,
            "pass": bool(rho > RATIO_MIN and rho > hi), "contra": bool(lo > 0 and rho < lo)}


def boot_lb(J: np.ndarray, same: np.ndarray, blk: np.ndarray, den_x: np.ndarray, den_n: np.ndarray, rng, B: int = N_BOOT) -> float | None:
    """The NOMINAL rule (checked, not registered): one-sided 95 % percentile lower bound of rho from a bootstrap of whole 30-day
    blocks (numerator J / n among same pairs and the comparator's pooled J / n, both resampled with the same blocks)."""
    u, inv = np.unique(blk, return_inverse=True)
    G = len(u)
    if G < 3:
        return None
    xs = np.bincount(inv, weights=(J & same).astype(float), minlength=G)
    ns = np.bincount(inv, weights=same.astype(float), minlength=G)
    dx = np.bincount(inv, weights=den_x, minlength=G)
    dn = np.bincount(inv, weights=den_n, minlength=G)
    idx = rng.integers(0, G, size=(B, G))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (xs[idx].sum(1) / ns[idx].sum(1)) / (dx[idx].sum(1) / dn[idx].sum(1))
    r = r[np.isfinite(r)]
    return float(np.percentile(r, 5)) if len(r) else None


def plant(J: np.ndarray, same: np.ndarray, r: float, p: float, rng) -> np.ndarray:
    """IP-1 alternative: among same pairs with J = 0, set J = 1 with probability q = (r - 1) p / (1 - p), so that P(J | same)
    moves from about p to about r p (independent Bernoulli additions; optimistic: real joint stops cluster in days)."""
    q = min(1.0, max(0.0, (r - 1.0) * p / (1.0 - p))) if p < 1 else 0.0
    add = same & ~J & (rng.random(len(J)) < q)
    return J | add


# ============================================================================ daily book series and ES5 (pure, unit-tested)
def day_marks(path_ts: np.ndarray, path_c: np.ndarray, side: int, entry: float, stop: float, entry_ms: int, exit_ms: int | None,
              final_r: float | None, costs: dict) -> tuple[np.ndarray, np.ndarray]:
    """(day index, R change) of one trade: the net R mark (trend_sleeves.net_r, peg entry, taker exit) at each UTC day end strictly
    inside the holding period (close of the last 1h bar ending at or before it), starting from 0 at entry; the last change takes
    the mark to the trade's own net R at its exit (open trades: the mark at the last close). Day k = [k DAY, (k + 1) DAY)."""
    from ai_trader.agent.trend_sleeves import net_r

    ts = np.asarray(path_ts, np.int64)
    c = np.asarray(path_c, float)
    ends = ts + H1
    end_ms = int(ends[-1]) if exit_ms is None else int(exit_ms)
    d0 = int(entry_ms) // DAY + 1
    d1 = (end_ms - 1) // DAY                                  # the exit's day
    dends = np.arange(d0, d1 + 1, dtype=np.int64) * DAY          # day ends strictly after entry and at or before the exit's day start
    j = np.searchsorted(ends, dends, side="right") - 1
    ok = j >= 0
    marks = np.where(ok, net_r(side, entry, stop, c[np.maximum(j, 0)], costs=costs), 0.0)
    if final_r is None:
        final_r = float(net_r(side, entry, stop, float(c[-1]), costs=costs))
    seq = np.r_[0.0, marks, float(final_r)]
    days = np.r_[(dends // DAY) - 1, d1]
    return days.astype(np.int64), np.diff(seq)


def es(x: np.ndarray, q: float = ES_Q) -> float:
    """Mean of the worst ceil(q n) values (the expected shortfall as a signed mean, negative when losses)."""
    x = np.asarray(x, float)
    k = max(1, int(math.ceil(q * len(x))))
    return float(np.partition(x, k - 1)[:k].mean())


def es_rows(X: np.ndarray, q: float = ES_Q) -> np.ndarray:
    k = max(1, int(math.ceil(q * X.shape[1])))
    return np.partition(X, k - 1, axis=1)[:, :k].mean(1)


def swap_test(s0: np.ndarray, s1: np.ndarray, blk: np.ndarray, rng, n_swap: int = N_SWAP) -> dict:
    """The ideation's companion: EDGE20's block label-swap randomisation applied to ES5 differences (the two books' daily series
    exchanged inside random 30-day blocks). D = ES5(s1) - ES5(s0); p_hi = P(D* >= D), p_lo = P(D* <= D) (+1 rule)."""
    D = es(s1) - es(s0)
    u, inv = np.unique(blk, return_inverse=True)
    fl = rng.random((n_swap, len(u))) < 0.5
    F = fl[:, inv]
    A1 = np.where(F, s0[None, :], s1[None, :])
    A0 = np.where(F, s1[None, :], s0[None, :])
    Dn = es_rows(A1) - es_rows(A0)
    tol = 1e-12 * max(1.0, abs(D))
    return {"D": float(D), "p_hi": float((1 + np.sum(Dn >= D - tol)) / (n_swap + 1)), "p_lo": float((1 + np.sum(Dn <= D + tol)) / (n_swap + 1))}


def d_cell(D: float, nulls: list[np.ndarray]) -> dict:
    """OSA's registered rule: hi / lo = the largest q95 / smallest q05 of the placebo-pair D over the null structures; pass iff
    D > hi (and D > 0); contra iff D < lo (and D < 0)."""
    nz = [x[np.isfinite(x)] for x in nulls]
    hi = float(max(np.percentile(x, 95) for x in nz))
    lo = float(min(np.percentile(x, 5) for x in nz))
    ph = max(float((1 + np.sum(x >= D)) / (len(x) + 1)) for x in nz)
    pl = max(float((1 + np.sum(x <= D)) / (len(x) + 1)) for x in nz)
    return {"D": float(D), "hi": hi, "lo": lo, "p_hi": ph, "p_lo": pl, "pass": bool(D > 0 and D > hi), "contra": bool(D < 0 and D < lo)}


def era_days(seg: str) -> tuple[int, int]:
    lo, hi = ERAS[seg]
    return lo // DAY, min(hi, BN_END) // DAY


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/clusrisk" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/clusrisk/)")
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
        raise SystemExit("CLUSRISK: premise.json missing (run the premise D-CLUSRISK-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"CLUSRISK: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"CLUSRISK: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("CLUSRISK",)) -> dict:
    """ai_trader.research.diary.entry, then only this entry's block and index line are captured (LF) for the commit on origin's
    blob (another programme may append in the same instant)."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    md = d / f"{datetime.fromisoformat(row['ts']):%Y-%m-%d}.md"
    with md.open("rb") as f:
        f.seek(s_md if md.name == f"{now():%Y-%m-%d}.md" else 0)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    head = f"## {row['ts'][11:16]} UTC [{kind}] {title}".encode("utf-8")
    i = b_md.find(head)
    if i < 0:
        raise RuntimeError("diary capture: own entry not found; stop and rebuild by hand")
    j = b_md.find(b"\n## ", i + 1)
    blk = b_md[i:] if j < 0 else b_md[i:j + 1]
    lines = [ln for ln in b_ix.splitlines(keepends=True) if json.loads(ln).get("ts") == row["ts"] and json.loads(ln).get("title") == title]
    if len(lines) != 1:
        raise RuntimeError("diary capture: own index line not found exactly once; stop and rebuild by hand")
    _append(f"{md.name}.append", blk)
    _append("index.jsonl.append", lines[0])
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
    root = Path(os.environ.get("CLUSRISK_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "clusrisk_ledger_root"))
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-02") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
