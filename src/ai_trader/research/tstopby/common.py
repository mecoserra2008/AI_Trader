"""TSTOPBY shared pieces (IDEATION-22 2027-01-02a, commit f450e59, programme 5 TSTOPBY; charter v4): constants, the per-trade
frame on BYSTREAM's frozen Bybit-only stream, the l - w statistic with TSTOPX's circular-shift rank-world null (reused) and a
within-block permutation check family, the overlay differences with EDGE20 / TSTOPX's studentized design-null t (reused), the
non-inferiority reading, guarded writes, the RB-1 gate and the captured appends.

Ids: D-TSTOPBY-P (premise, descriptive), MEC-TSTOP-R72SIGN-BY (mechanical, prior 0.26: is a Bybit-only spec A trade under water at
72 h usually a loser?), OVL-TSTOPDEEP-BY (overlay, prior 0.03: exit at the 72 h mark only if open net R < -0.5 there),
OVL-BACKSTOP50-BY (overlay, prior 0.03: the signal exit with a 1,200 h backstop, non-inferiority at -0.05 R per trade) and, where
the premise's holdout power is below 0.5, their IP-1 later reads (blocked on a by1h refresh, a user decision).

Inputs are read-only: BYSTREAM's frozen stream (data/research/bystream/stream.parquet via bystream.common.gate / read_stream: spec
A on CAPTRUE's Bybit-only coins walked by tstop.core.walk_symbol at stop_k(4.0) = 3.96, with edge20.book.time_stop_r at 24 / 72 /
120 / 1,200 h stored per trade), tstopx.common (lw, admissible_shifts, shift_null, mec_cell, t_cell; frozen), edge20.common
(boot_worlds, t_stat, design_thresholds, block_ids, flip_test; frozen), tstop.core (rank_scores, cell_sample; frozen). Frozen /
pinned code is imported, never edited. Derived data go to data/research/tstopby/ (guarded, < 20 MB). Nothing is downloaded or
deleted; no lake write; config/, crates/, desk loops, the engine, gates and the live time stops are read at most. Principle 1: no
LLM decision is evaluated.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from ai_trader.research.bystream import common as BS
from ai_trader.research.edge20 import common as E20
from ai_trader.research.tstopx import common as TX

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "tstopby"
CAP = OUT / "append"
VERSION = "tstopby.v1"
PROGRAMME = "TSTOPBY"
SEED = 20270105
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
SEGS = BS.SEGS                                  # IS 2024-07-01 .. 2026-06-30 (entries from 2025-02; one regime), HO 2026-07-01 .. 12-28
SEG_LIST = ("IS", "HO")
INF = np.iinfo(np.int64).max
iso, ms, log, jsonable, sha_file, origin_text = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file, BS.origin_text
holm, sidak = TX.holm, TX.sidak
lw, admissible_shifts, shift_null, mec_cell, t_cell = TX.lw, TX.admissible_shifts, TX.shift_null, TX.mec_cell, TX.t_cell
t_stat, boot_worlds, design_thresholds, block_ids = E20.t_stat, E20.boot_worlds, E20.design_thresholds, E20.block_ids

BLOCK_D = 30                                    # calendar-day blocks from each segment's start (EDGE19 / EDGE20 / TSTOPX)
TS_H = 72.0
BACKSTOP_H = 1200.0
# MEC-TSTOP-R72SIGN-BY (TSTOPX's registered construction)
LW_MIN = 0.20
WORLD_B = (30, 90)
WORLD_CHECK = 60
P_GRID = (0.3, 0.5, 0.7)
N_WORLD = 2000
N_PERM = 1000                                   # check family: u-scores permuted within 30-day entry blocks
LW_ALTS = {"0.20": (0.60, 0.40), "0.30": (0.65, 0.35), "0.40": (0.70, 0.30)}
# OVL-TSTOPDEEP-BY
U_DEEP = -0.5                                   # the deeper condition (IDEATION-21's pre-stated arm; TW-1)
DEEP_EFFECT = 0.10                              # pre-stated effect for IP-1 power: +-0.10 R per trade (TSTOPX's COND effect)
# OVL-BACKSTOP50-BY
NI_MARGIN = -0.05                               # non-inferiority margin, R per trade (ideation)
BS_EFFECTS = (0.0, -0.10)                       # true D for IP-1 power: 0 (NI pass) and -0.10 (contradiction)
N_WORLD_T = 1000

FAMILY = {"D-TSTOPBY-P": "DESKAUD", "MEC-TSTOP-R72SIGN-BY": "DESKAUD", "OVL-TSTOPDEEP-BY": "TRISK", "OVL-BACKSTOP50-BY": "TRISK",
          "MEC-TSTOP-R72SIGN-BY-L": "DESKAUD", "OVL-TSTOPDEEP-BY-L": "TRISK", "OVL-BACKSTOP50-BY-L": "TRISK"}
PRIOR = {"MEC-TSTOP-R72SIGN-BY": 0.26, "OVL-TSTOPDEEP-BY": 0.03, "OVL-BACKSTOP50-BY": 0.03, "MEC-TSTOP-R72SIGN-BY-L": 0.26,
         "OVL-TSTOPDEEP-BY-L": 0.03, "OVL-BACKSTOP50-BY-L": 0.03}
KIND = {"MEC-TSTOP-R72SIGN-BY": "mechanical", "OVL-TSTOPDEEP-BY": "overlay", "OVL-BACKSTOP50-BY": "overlay"}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ the per-trade frame (pure, unit-tested)
def frame(S: dict) -> dict:
    """Derived per-trade columns: closed flag, the signal R (net R for closed trades; the last close's mark, m2m_r, for trades open
    at the data end), and each stored mark's (R, fired)."""
    closed = S["exit_i"] < INF
    rsig = np.where(closed, S["R"], np.asarray(S["m2m_r"], float))
    out = {"closed": closed, "R_sig": rsig.astype(float), "entry": S["entry_ms"].astype(np.int64)}
    for H in (24, 72, 120, 1200):
        out[f"f{H}"] = np.asarray(S[f"ts{H}_fired"], bool)
        out[f"r{H}"] = np.asarray(pd_float(S[f"ts{H}_r"]), float)
    return out


def pd_float(x) -> np.ndarray:
    a = np.asarray(x, dtype=object)
    return np.asarray([np.nan if v is None else float(v) for v in a], float)


def bounds(seg) -> tuple[int, int]:
    """A segment name ('IS' / 'HO') or an explicit (lo, hi) entry window in ms (the later reads)."""
    return SEGS[seg] if isinstance(seg, str) else (int(seg[0]), int(seg[1]))


def seg_mask(F: dict, seg) -> np.ndarray:
    lo, hi = bounds(seg)
    return (F["entry"] >= lo) & (F["entry"] < hi)


def deep_r(F: dict, H: int = 72, cut: float = U_DEEP) -> np.ndarray:
    """Conditional time stop: the H-hour mark's R when the trade is still open there with open net R < cut; else the signal R."""
    f, r = F[f"f{H}"], F[f"r{H}"]
    return np.where(f & np.isfinite(r) & (r < cut), r, F["R_sig"])


def backstop_r(F: dict, H: int = 1200) -> np.ndarray:
    """Signal exit with an H-hour backstop: the mark's R when the trade is still open there; else the signal R."""
    f, r = F[f"f{H}"], F[f"r{H}"]
    return np.where(f & np.isfinite(r), r, F["R_sig"])


def mec_sample(F: dict, seg) -> dict:
    """MEC's population in entry order: closed trades of the segment still open at the 72 h mark; win = signal net R > 0; r72 = the
    mark's open net R (u = r72 < 0 is computed only by run.py)."""
    m = seg_mask(F, seg) & F["closed"] & F["f72"]
    ix = np.flatnonzero(m)
    ix = ix[np.argsort(F["entry"][ix], kind="stable")]
    return {"ix": ix, "win": F["R_sig"][ix] > 0, "day": F["entry"][ix] // DAY, "r72": F["r72"][ix], "entry": F["entry"][ix]}


def blk_sums(x: np.ndarray, entry: np.ndarray, seg) -> tuple[np.ndarray, np.ndarray]:
    """Per 30-day entry block (blocks with trades only, from the segment start): sum of x and the trade count."""
    lo, _ = bounds(seg)
    b = block_ids(entry, lo, BLOCK_D)
    _, inv = np.unique(b, return_inverse=True)
    return np.bincount(inv, weights=x).astype(float), np.bincount(inv).astype(float)


def t_se(d_b: np.ndarray, n_b: np.ndarray) -> dict:
    """D = sum d / sum n with the linearised CR1 se over blocks (edge20.common.t_stat's formula) and t = D / se."""
    d_b, n_b = np.asarray(d_b, float), np.asarray(n_b, float)
    G = len(d_b)
    D = float(d_b.sum() / n_b.sum())
    z = d_b - D * n_b
    se = float(np.sqrt(G / max(G - 1, 1) * (z @ z)) / n_b.sum())
    return {"D": D, "se": se, "t": D / se if se > 0 else float(np.sign(D) * np.inf), "G": int(G), "n": int(n_b.sum())}


def ni_cell(D: float, se: float, thr: dict, tnulls: list[np.ndarray], margin: float = NI_MARGIN) -> dict:
    """OVL-BACKSTOP50-BY's registered reading: t_NI = (D - margin) / se, t0 = D / se; pass iff D > margin and t_NI > hi; contra iff
    D < 0 and t0 < lo; p_ni = the largest over the null t samples of P(t* >= t_NI), p_contra of P(t* <= t0) (+1 rule)."""
    t_ni, t0 = (D - margin) / se, D / se
    nz = [x[np.isfinite(x)] for x in tnulls]
    p_ni = max(float((1 + np.sum(x >= t_ni)) / (len(x) + 1)) for x in nz)
    p_c = max(float((1 + np.sum(x <= t0)) / (len(x) + 1)) for x in nz)
    return {"D": float(D), "se": float(se), "t_ni": float(t_ni), "t0": float(t0), "hi": thr["hi"], "lo": thr["lo"], "margin": margin,
            "lb": float(D - thr["hi"] * se), "p_ni": p_ni, "p_contra": p_c, "pass": bool(D > margin and t_ni > thr["hi"]),
            "contra": bool(D < 0 and t0 < thr["lo"])}


def perm_null(win: np.ndarray, score_fn, entry: np.ndarray, seg, p, n_world: int, rng) -> np.ndarray:
    """Check family for MEC: the u-scores (rank scores, no location) are permuted among trades entered in the same 30-day block
    (block composition kept, the trade-level link to the outcome broken); u* = score < p; l - w per world."""
    lo, _ = bounds(seg)
    b = block_ids(entry, lo, BLOCK_D)
    groups = [np.flatnonzero(b == g) for g in np.unique(b)]
    win = np.asarray(win, bool)
    out = np.empty(n_world)
    for w in range(n_world):
        s = score_fn(rng)
        s2 = s.copy()
        for gi in groups:
            s2[gi] = s[rng.permutation(gi)]
        out[w] = lw(s2 < p, win)
    return out


def proxy_worlds(F: dict, seg, sub: np.ndarray, rng, n_world: int = N_WORLD_T) -> dict:
    """Real-noise worlds of both skews: x = +-(R_sig - mean over the subset) on the subset, 0 elsewhere; block sums over the
    segment's trades (weights = all trades per block), resampled as whole blocks (edge20.common.boot_worlds)."""
    me = seg_mask(F, seg)
    R = F["R_sig"][me]
    s = np.asarray(sub, bool)[me]
    x0 = np.where(s, R - R[s].mean(), 0.0) if s.any() else np.zeros(len(R))
    out = {}
    for sgn, name in ((-1.0, "left"), (1.0, "right")):
        d_b, n_b = blk_sums(sgn * x0, F["entry"][me], seg)
        out[name] = boot_worlds(d_b, n_b, n_world, rng)
    return out


OVL_PROXIES = {"deep": ("p1_all", "p2_open72"), "backstop": ("p1_all", "p3_held1200")}


def proxy_subsets(F: dict) -> dict:
    return {"p1_all": np.ones(len(F["entry"]), bool), "p2_open72": F["f72"].copy(), "p3_held1200": F["f1200"].copy()}


def ovl_lines(F: dict, seg, ov: str, rng, n_world: int = N_WORLD_T) -> tuple[dict, list[np.ndarray]]:
    """The registered overlay lines for one segment / window: the widest q95 / q05 of the CR1 t over the overlay's proxies' worlds
    of both skews. Returns (thresholds, the t samples)."""
    subs = proxy_subsets(F)
    ts = []
    for p in OVL_PROXIES[ov]:
        w = proxy_worlds(F, seg, subs[p], rng, n_world)
        ts += [t_stat(*w["left"])[1], t_stat(*w["right"])[1]]
    return design_thresholds(ts), ts


def mec_lines(win: np.ndarray, r72: np.ndarray, entry: np.ndarray, seg, rng, n_world: int = N_WORLD, n_perm: int = N_PERM) -> tuple[dict, list[np.ndarray]]:
    """The registered MEC lines for one segment / window: the widest q95 / q05 of l - w over TSTOPX's circular-shift rank worlds
    (B 30 / 90, p grid) and the within-block permutation worlds (p grid). Returns (thresholds, the samples)."""
    from ai_trader.research.tstop import core as TK

    day = np.asarray(entry, np.int64) // DAY

    def score_fn(g):
        return TK.rank_scores(r72, g)

    zs = []
    for Bd in WORLD_B:
        for p in P_GRID:
            z = shift_null(win, score_fn, day, Bd, p, n_world, rng)["stats"]
            if len(z):
                zs.append(z)
    for p in P_GRID:
        zs.append(perm_null(win, score_fn, entry, seg, p, n_perm, rng))
    return {"hi": float(max(np.percentile(z, 95) for z in zs)), "lo": float(min(np.percentile(z, 5) for z in zs))}, zs


def seg_verdicts(cells: dict) -> dict:
    """IS supports iff the IS cell passes; contradicts iff it contradicts; HO supports iff IS supports and HO passes; HO contradicts
    iff HO contradicts; inconclusive otherwise (one regime: IS is one cell)."""
    c_is, c_ho = cells.get("IS") or {}, cells.get("HO") or {}
    v_is = "supports" if c_is.get("pass") else ("contradicts" if c_is.get("contra") else "inconclusive")
    v_ho = "supports" if (v_is == "supports" and c_ho.get("pass")) else ("contradicts" if c_ho.get("contra") else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/tstopby" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tstopby/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def gate() -> dict:
    """RB-1: BYSTREAM's gate (premise all_pass, stream sha unchanged), then TSTOPBY's premise all_pass with its inputs unchanged."""
    BS.gate()
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("TSTOPBY: premise.json missing (run tstopby.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"TSTOPBY: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"TSTOPBY: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ captured appends, ledger counts
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    """Origin copies of the registry, results, trials and forward reads for ledger counts (TSTOPBY_LEDGER_ROOT or a temp folder)."""
    root = Path(os.environ.get("TSTOPBY_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "tstopby_ledger_root"))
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
