"""BYBOOK shared pieces (IDEATION-22 2027-01-02a, commit f450e59, programme 2 BYBOOK; charter v4): constants, the pair frame on
the frozen Bybit-only stream, the joint-stop ratio and its placebo structures (CLUSRISK's, reused), day-clustered planting, the
first-come book with its within-day arrival null, the refused-vs-admitted difference with its studentized reading, guarded
writes and the RB-1 gate.

Ids: D-BYBOOK-P (premise, descriptive), MEC-CLUS-JOINTSTOP-BY (mechanical, prior 0.26: do same-cluster trades stop out
together on the Bybit-only stream?), MEC-REFUSED-BY (mechanical, prior 0.26: are the trades a 3-slot first-come book refuses no
worse than the ones it admits?), MEC-CLUS-JOINTSTOP-BY-L (later read, blocked on a by1h refresh).

Inputs are read-only: BYSTREAM's frozen stream (data/research/bystream/stream.parquet via bystream.common.read_stream / gate),
CLUSX's frozen by1h clusters (clusx.frozen._rows('by1h'), never rebuilt), clusrisk.common (joint_stop, concurrent_pairs,
id_table, relabel, rename, same_code, ratio, ratio_cell; frozen) and edge20.book (candidates, run_book; frozen). Derived data go
to data/research/bybook/ (guarded, < 20 MB). Nothing is downloaded or deleted; no lake write; config/, crates/, desk loops, the
engine and gates are read at most. Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ai_trader.research.bystream import common as BS

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "bybook"
CAP = OUT / "append"
VERSION = "bybook.v1"
PROGRAMME = "BYBOOK"
SEED = 20270103
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
SEGS = BS.SEGS                                  # IS 2024-07-01 .. 2026-06-30 (entries from 2025-02; one regime), HO 2026-07-01 .. 12-28
INF = np.iinfo(np.int64).max
iso, ms, log, jsonable, sha_file = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file

# MEC-CLUS-JOINTSTOP-BY
PART = "unlab"                                  # CLUSX's unlabelled Bybit-only core (the by1h file has no 'lab' partition)
PART_ARM = "all"
WIN_H = 24.0
WIN_ARMS = (12.0, 48.0)
RATIO_MIN = 1.5
N_DEN = 400
N_NULL = 1000
R_EFFECT = 2.0
R_ARMS = (1.5, 3.0)
# MEC-REFUSED-BY
SLOTS = 3
SLOT_ARMS = (5, 10)
NI_MARGIN = -0.10                               # non-inferiority margin (R per trade)
BLOCK_D = 30
N_PERM = 1000                                   # within-block label permutation worlds
N_REPLAY = 500                                  # within-day arrival (order) replay worlds
D_EFFECTS = (0.0, -0.05, 0.10)                  # true D for IP-1 power (0 = refused as good as admitted; pre-stated)
FULL_SPLIT_H = 24.0                             # arm: refused when the book had been full < 24 h vs longer

FAMILY = {"D-BYBOOK-P": "DESKAUD", "MEC-CLUS-JOINTSTOP-BY": "DESKAUD", "MEC-REFUSED-BY": "DESKAUD", "MEC-CLUS-JOINTSTOP-BY-L": "DESKAUD"}
PRIOR = {"MEC-CLUS-JOINTSTOP-BY": 0.26, "MEC-REFUSED-BY": 0.26, "MEC-CLUS-JOINTSTOP-BY-L": 0.26}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ pairs (uses clusrisk's frozen functions)
def pair_frame(S: dict, rows: list[dict]) -> dict:
    from ai_trader.research.clusrisk import common as CR

    syms = sorted(set(S["symbol"].tolist()))
    six = {s: i for i, s in enumerate(syms)}
    sym_i = np.asarray([six[s] for s in S["symbol"]], np.int64)
    P = CR.concurrent_pairs(sym_i, S["side"], S["entry_ms"], S["exit_i"])
    org = np.asarray([int(r["origin_ms"]) for r in rows], np.int64)
    q = np.searchsorted(org, P["t"], side="right") - 1
    T = {p: CR.id_table(rows, syms, p) for p in (PART, PART_ARM)}
    bb = np.zeros((len(rows), len(syms)), bool)
    for k, r in enumerate(rows):
        b = set(r["btc_beta"])
        bb[k] = [s in b for s in syms]
    seg = np.full(len(P["t"]), "", dtype=object)
    for e, (lo, hi) in SEGS.items():
        seg[(P["t"] >= lo) & (P["t"] < hi)] = e
    return {**P, "q": q, "qq": np.maximum(q, 0), "ok": q >= 0, "syms": syms, "as": sym_i[P["a"]], "bs": sym_i[P["b"]], "T": T, "BB": bb, "seg": seg}


def pair_day_arr(S: dict, PF: dict) -> np.ndarray:
    """Each pair's day: the UTC day of the earlier exit (the later entry's day when a trade is still open)."""
    x = np.minimum(S["exit_i"][PF["a"]], S["exit_i"][PF["b"]])
    return np.where(x < INF, x // DAY, PF["t"] // DAY)


def same_in(Cw: np.ndarray, PF: dict, idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(eligible, same) per pair (optionally on a subset idx) under a code table; pairs before the first origin are ineligible."""
    from ai_trader.research.clusrisk import common as CR

    if idx is None:
        idx = np.arange(len(PF["t"]))
    el, s = CR.same_code(Cw, PF["qq"][idx], PF["as"][idx], PF["bs"][idx])
    ok = PF["ok"][idx]
    return el & ok, s & ok


def placebo(Cw: np.ndarray, rng, mode: str) -> np.ndarray:
    from ai_trader.research.clusrisk import common as CR

    if mode == "rename":
        return CR.rename(Cw, rng)
    return CR.relabel(Cw, rng, mode == "persistent")


def plant_days(J: np.ndarray, same: np.ndarray, day: np.ndarray, r: float, pbar: float, rng) -> np.ndarray:
    """IP-1 alternative with day clustering (not Bernoulli): among same pairs with J = 0, whole days are switched to J = 1, each
    day with probability q = (r pbar - P(J | same)) n_same / (same pairs with J = 0), so that P(J | same) moves to about r pbar in
    expectation; the added joint stops arrive in day clusters, as real co-stops do. day = the pair's day (earlier exit's UTC day)."""
    n = int(same.sum())
    if n == 0:
        return J.copy()
    cand = same & ~J
    nc = int(cand.sum())
    target = max(0.0, r * pbar * n - float((J & same).sum()))
    if nc == 0 or target <= 0:
        return J.copy()
    q = min(1.0, target / nc)
    u, inv = np.unique(day[cand], return_inverse=True)
    pick = rng.random(len(u)) < q
    out = J.copy()
    ci = np.flatnonzero(cand)
    out[ci[pick[inv]]] = True
    return out


# ============================================================================ the book and its null (edge20.book frozen)
def candidates(S: dict, entry: np.ndarray | None = None, exit_: np.ndarray | None = None, rank: np.ndarray | None = None) -> dict:
    """Stream trades (closed and open) in entry order; ties at one entry time by symbol name (registered) or by `rank`."""
    e = S["entry_ms"].astype(np.int64) if entry is None else entry
    x = S["exit_i"] if exit_ is None else exit_
    if rank is None:
        rank = np.unique(S["symbol"], return_inverse=True)[1]
    o = np.lexsort((rank, e))
    o = o[e[o] >= BS.BY_START]
    return {"idx": o, "sym": [S["symbol"][i] for i in o], "entry_ms": e[o], "exit_ms": x[o], "R": S["R"][o]}


def run_book(cd: dict, slots: int, table=None, oidx=None) -> dict:
    from ai_trader.research.edge20 import book as B

    if table is None:
        table, oidx = [{}], np.zeros(len(cd["sym"]), np.int64)
    return B.run_book(cd, oidx, table, slots=slots)


def replay_world(S: dict, rng) -> dict:
    """The within-day arrival null: each trade's entry moves to a random 4h close of its own UTC entry day (its exit moves by the
    same amount; open trades stay open), ties broken at random. Real trades, real R, real holds; only the order within a day is
    random."""
    e = S["entry_ms"].astype(np.int64)
    ne = (e // DAY) * DAY + H4 * rng.integers(0, 6, size=len(e))
    x = S["exit_i"]
    nx = np.where(x == INF, INF, x + (ne - e))
    return candidates(S, ne, nx, rng.permutation(len(e)))


def seg_mask(cd: dict, S: dict, seg: str) -> np.ndarray:
    """Candidates whose ORIGINAL entry is in the segment (the trade's identity decides its segment in every world)."""
    lo, hi = SEGS[seg]
    e0 = S["entry_ms"][cd["idx"]]
    return (e0 >= lo) & (e0 < hi)


def blocks(S: dict, cd: dict, seg: str) -> np.ndarray:
    lo, _ = SEGS[seg]
    e0 = S["entry_ms"][cd["idx"]].astype(np.int64)
    return (e0 // DAY - lo // DAY) // BLOCK_D


def diff_stat(R: np.ndarray, f: np.ndarray, a: np.ndarray, blk: np.ndarray) -> dict:
    """D = mean R(F) - mean R(A) over closed trades (finite R), with the linearised CR1 se over 30-day entry blocks:
    z_g = (S_F,g - m_F n_F,g) / N_F - (S_A,g - m_A n_A,g) / N_A; se = sqrt(G / (G - 1) sum z_g^2)."""
    fin = np.isfinite(R)
    f, a = f & fin, a & fin
    nF, nA = int(f.sum()), int(a.sum())
    if nF < 2 or nA < 2:
        return {"D": None, "se": None, "nF": nF, "nA": nA, "G": 0}
    mF, mA = float(R[f].mean()), float(R[a].mean())
    u, inv = np.unique(blk[f | a], return_inverse=True)
    G = len(u)
    Rf, Ra = np.where(f, R, 0.0)[f | a], np.where(a, R, 0.0)[f | a]
    cf, ca = f[f | a].astype(float), a[f | a].astype(float)
    SF, SA = np.bincount(inv, Rf, G), np.bincount(inv, Ra, G)
    NF, NA = np.bincount(inv, cf, G), np.bincount(inv, ca, G)
    z = (SF - mF * NF) / nF - (SA - mA * NA) / nA
    se = float(np.sqrt(G / max(G - 1, 1) * (z @ z))) if G > 1 else float("nan")
    return {"D": mF - mA, "se": se, "nF": nF, "nA": nA, "G": int(G), "mF": mF, "mA": mA}


def perm_world(R: np.ndarray, f: np.ndarray, a: np.ndarray, blk: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Within-block label permutation: inside each 30-day block the F / A labels of the closed book trades are shuffled (counts
    kept): true D = 0, heavy tails and block timing kept."""
    fin = np.isfinite(R)
    m = (f | a) & fin
    nf, na = f.copy(), a.copy()
    for g in np.unique(blk[m]):
        ii = np.flatnonzero(m & (blk == g))
        lab = f[ii].copy()
        rng.shuffle(lab)
        nf[ii], na[ii] = lab, ~lab
    return nf, na


def ni_cell(st: dict, hi_t: float, lo_t: float, t_nulls: list[np.ndarray]) -> dict:
    """Registered reading of MEC-REFUSED-BY in one segment: t_NI = (D - margin) / se, t0 = D / se. pass iff D > margin and
    t_NI > hi_t; contra iff t0 < lo_t (refused trades significantly worse). p_ni = the largest over the t nulls of
    P(t* >= t_NI); p_contra = the largest of P(t* <= t0) (+1 rule)."""
    if st.get("D") is None or not st.get("se") or not np.isfinite(st["se"]):
        return {**st, "pass": False, "contra": False}
    t_ni = (st["D"] - NI_MARGIN) / st["se"]
    t0 = st["D"] / st["se"]
    nz = [x[np.isfinite(x)] for x in t_nulls]
    p_ni = max(float((1 + np.sum(x >= t_ni)) / (len(x) + 1)) for x in nz)
    p_c = max(float((1 + np.sum(x <= t0)) / (len(x) + 1)) for x in nz)
    return {**st, "t_ni": float(t_ni), "t0": float(t0), "hi_t": hi_t, "lo_t": lo_t, "lb_ni": float(st["D"] - hi_t * st["se"]),
            "p_ni": p_ni, "p_contra": p_c, "pass": bool(st["D"] > NI_MARGIN and t_ni > hi_t), "contra": bool(t0 < lo_t)}


def seg_verdicts(cells: dict) -> dict:
    """IS supports iff the IS cell passes; contradicts iff it contradicts; HO supports iff IS supports and HO passes; HO
    contradicts iff HO contradicts."""
    c_is, c_ho = cells.get("IS") or {}, cells.get("HO") or {}
    v_is = "supports" if c_is.get("pass") else ("contradicts" if c_is.get("contra") else "inconclusive")
    v_ho = "supports" if (v_is == "supports" and c_ho.get("pass")) else ("contradicts" if c_ho.get("contra") else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/bybook" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/bybook/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def gate() -> dict:
    """RB-1: BYSTREAM's gate (premise all_pass, stream sha unchanged), then BYBOOK's premise all_pass with its inputs unchanged."""
    BS.gate()
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("BYBOOK: premise.json missing (run bybook.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"BYBOOK: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"BYBOOK: input {rel} changed since the premise (RB-1)")
    return pr
