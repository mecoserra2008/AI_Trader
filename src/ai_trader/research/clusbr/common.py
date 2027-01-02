"""CLUSBR shared pieces (IDEATION-23 2027-01-02b, commit 47a6c07, programme 4 CLUSBR; charter v4): constants, the point-in-time
cluster breadth of each stream entry, the placebo partitions (CLUSRISK's structures), the breadth-priority book, the null families,
guarded writes, the RB-1 gate and the captured appends.

Ids: D-CLUSBR-P (premise, descriptive), MEC-CLUSBR-BY (mechanical, prior 0.26: do spec A entries whose cluster mates trend the
same way earn more net R?), OVL-CLUSBR-BOOK-BY (overlay, prior 0.03: a 3-slot book that admits simultaneous candidates in order of
breadth vs the first-come book) and IP-1 later reads where the premise's holdout power is below 0.5 (blocked on a by1h refresh).

Breadth (point in time). For a stream entry on coin c at the 4h close t: the CLUSX frozen by1h partition 'unlab' in force at t
(the latest monthly origin <= t; built from the 720 h before the origin, clusx.frozen) gives c's cluster; mates = the other members.
Each mate's trailing 30-day log return at t = ln(close of its last valid by1h bar closing at or before t) - ln(close of its last
valid bar closing at or before t - 30 d), valid iff the first bar closes after t - 4 h and the second after t - 31 d (only bars
closed by t are read). B = (mates whose return has the trade's sign) / (mates with a valid return). The trade qualifies iff c is in
the partition, its cluster has >= 3 members and >= 2 mates have a valid return. F: B >= 0.5; A: B < 0.5.

Inputs are read-only: BYSTREAM's frozen stream (bystream.common.gate / read_stream), CLUSX's frozen by1h clusters
(data/research/clusx/clusters_by1h.json; clusrisk.common.id_table / relabel / rename), casclong/by1h bars through
specliq.common.read_bars (stresscorr.data.valid_bars), SPECLIQ's features.npz (basket-hedged R, sha-gated), the frozen book
(bybook.common.candidates / run_book / replay_world; edge20.book) and SPECLIQ's frozen pure functions (wdiff, t_worlds, lines,
t_cell, power, book_days, book_t, book_blockboot). Derived data go to data/research/clusbr/ (guarded, < 20 MB). Nothing is
downloaded or deleted; no lake write; config/, crates/, desk code, desk loops, the engine and gates are read at most. Principle 1:
no LLM decision is evaluated.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ai_trader.research.bystream import common as BS
from ai_trader.research.specliq import common as SQ

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "clusbr"
CAP = OUT / "append"
CLUS = ROOT / "data" / "research" / "clusx" / "clusters_by1h.json"
VERSION = "clusbr.v1"
PROGRAMME = "CLUSBR"
SEED = 20270108
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
SEGS = BS.SEGS
SEG_LIST = ("IS", "HO")
INF = np.iinfo(np.int64).max
iso, ms, log, jsonable, sha_file, origin_text = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file, BS.origin_text

PART = "unlab"                                  # registered partition (BYBOOK's; the by1h file has no 'lab' partition)
PART_ARM = "all"                                # arm: every by1h crypto coin (labelled Bybit-only coins included)
RET_D = 30                                      # trailing return window (days)
FRESH_H = 4                                     # the mate's last bar must close within 4 h before t
BACK_TOL_D = 1                                  # the 30-day-back bar must close within 1 day before t - 30 d
MIN_SIZE = 3                                    # cluster size (members incl. the traded coin)
MIN_VALID = 2                                   # mates with a valid trailing return
B_CUT = 0.5
INVALID = -128
BLOCK_D = SQ.BLOCK_D                            # 30-day entry blocks
WEEK_D = SQ.WEEK_D
SHIFT_MIN_D = SQ.SHIFT_MIN_D
N_WORLD = 1000
N_WORLD_BOOK = 400
SLOTS = 3
SLOT_ARMS = (5, 10)
EFFECTS = (0.2, 0.4)                            # planted F - A (R per trade) for IP-1 power
BOOK_EFFECTS = (0.5, 1.0)                       # planted improvement, R per trade whose admission differs between the books
HAIRCUT = 0.5                                   # DCHK22's power haircut (reported beside)
STRUCT_FAMS = ("rename", "relabel_p", "relabel_m")   # CLUSRISK's three structures (uncentred: cluster identity carries nothing)
CENTRED_FAMS = ("perm30", "dayshift", "blockboot+", "blockboot-")   # SPECLIQ's lesson: perm30 centred; block bootstrap both skews
MEC_FAMS = STRUCT_FAMS + CENTRED_FAMS
BOOK_FAMS = ("rename", "relabel_p", "perm30", "dayshift", "replay", "blockboot+", "blockboot-")

FAMILY = {"D-CLUSBR-P": "DESKAUD", "MEC-CLUSBR-BY": "DESKAUD", "OVL-CLUSBR-BOOK-BY": "TRISK",
          "MEC-CLUSBR-BY-L": "DESKAUD", "OVL-CLUSBR-BOOK-BY-L": "TRISK"}
PRIOR = {"MEC-CLUSBR-BY": 0.26, "OVL-CLUSBR-BOOK-BY": 0.03, "MEC-CLUSBR-BY-L": 0.26, "OVL-CLUSBR-BOOK-BY-L": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ breadth (pure, unit-tested)
def trailing_sign(ts: np.ndarray, close: np.ndarray, times: np.ndarray, ret_d: int = RET_D) -> np.ndarray:
    """Sign (+1 / -1 / 0) of the trailing ret_d-day log return at each instant in `times` from bars opening at ts (valid bars only,
    closes at ts + 1 h); INVALID where either bar is missing or stale (see the module docstring)."""
    out = np.full(len(times), INVALID, np.int8)
    if len(ts) < 2:
        return out
    ends = np.asarray(ts, np.int64) + H1
    t = np.asarray(times, np.int64)
    i1 = np.searchsorted(ends, t, side="right") - 1
    t0 = t - ret_d * DAY
    i0 = np.searchsorted(ends, t0, side="right") - 1
    ok = (i1 >= 0) & (i0 >= 0)
    j1, j0 = np.maximum(i1, 0), np.maximum(i0, 0)
    ok &= (ends[j1] > t - FRESH_H * H1) & (ends[j0] > t0 - BACK_TOL_D * DAY)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(close[j1] / close[j0])
    ok &= np.isfinite(r)
    out[ok] = np.sign(r[ok]).astype(np.int8)
    return out


def breadth(Ctab: np.ndarray, q: np.ndarray, j: np.ndarray, tau: np.ndarray, side: np.ndarray, SG: np.ndarray,
            min_size: int = MIN_SIZE, min_valid: int = MIN_VALID) -> dict:
    """Per trade: cluster size, valid mates, same-sign mates, B and the qualification flag under the code table Ctab (origins x
    universe coins; -1 outside the partition; codes unique per origin). q: origin index (-1 before the first origin); j: the traded
    coin's universe column (-1 if absent); tau: row of SG (times x universe coins; +1 / -1 / 0 / INVALID); side: +1 / -1."""
    n = len(q)
    size = np.zeros(n, np.int64)
    nval = np.zeros(n, np.int64)
    nmatch = np.zeros(n, np.int64)
    for qq in np.unique(q[q >= 0]):
        ii = np.flatnonzero(q == qq)
        codes = Ctab[qq]
        own = np.where(j[ii] >= 0, codes[np.maximum(j[ii], 0)], -1)
        keep = own >= 0
        if not keep.any():
            continue
        ii, own = ii[keep], own[keep]
        pool = np.flatnonzero(codes >= 0)
        K = int(codes[pool].max()) + 1
        cnt = np.bincount(codes[pool], minlength=K)
        H = np.zeros((len(pool), K), np.float32)
        H[np.arange(len(pool)), codes[pool]] = 1.0
        taus, inv = np.unique(tau[ii], return_inverse=True)
        M = SG[taus][:, pool]
        P = (M == 1).astype(np.float32) @ H
        N = (M == -1).astype(np.float32) @ H
        V = (M != INVALID).astype(np.float32) @ H
        s_own = SG[tau[ii], j[ii]]
        pos = np.rint(P[inv, own]).astype(np.int64) - (s_own == 1)
        neg = np.rint(N[inv, own]).astype(np.int64) - (s_own == -1)
        val = np.rint(V[inv, own]).astype(np.int64) - (s_own != INVALID)
        size[ii] = cnt[own]
        nval[ii] = val
        nmatch[ii] = np.where(side[ii] > 0, pos, neg)
    with np.errstate(divide="ignore", invalid="ignore"):
        B = np.where(nval > 0, nmatch / np.maximum(nval, 1), np.nan)
    qual = (size >= min_size) & (nval >= min_valid)
    return {"size": size, "nval": nval, "nmatch": nmatch, "B": B, "qual": qual}


def groups(br: dict, cut: float = B_CUT) -> tuple[np.ndarray, np.ndarray]:
    return br["qual"] & (br["B"] >= cut), br["qual"] & (br["B"] < cut)


def breadth_rank(B: np.ndarray, qual: np.ndarray, symcode: np.ndarray) -> np.ndarray:
    """Tie rank for bybook.common.candidates at one entry instant: higher B first; trades without a breadth (not qualified) rank
    as B = 0.5; remaining ties by symbol (the registered first-come tie rule)."""
    Bf = np.where(qual, B, 0.5)
    o = np.lexsort((symcode, -Bf))
    r = np.empty(len(B), np.int64)
    r[o] = np.arange(len(B))
    return r


def placebo(T: np.ndarray, rng, fam: str) -> np.ndarray:
    """CLUSRISK's placebo partitions (clusrisk.common, frozen): renamed coins (the whole code table's columns permuted: sizes,
    persistence and co-held-coin concentration kept), persistent same-size random partitions, monthly random partitions."""
    from ai_trader.research.clusrisk import common as CR

    if fam == "rename":
        return CR.rename(T, rng)
    if fam == "relabel_p":
        return CR.relabel(T, rng, True)
    if fam == "relabel_m":
        return CR.relabel(T, rng, False)
    raise ValueError(fam)


def diff(y: np.ndarray, f: np.ndarray, a: np.ndarray, blk: np.ndarray) -> dict:
    """D = mean y(F) - mean y(A) on the used trades (f | a) with the linearised CR1 se over the 30-day blocks among them
    (specliq.common.wdiff, bybook.common.diff_stat's formula)."""
    u = f | a
    if f.sum() < 2 or a.sum() < 2:
        return {"D": float("nan"), "se": float("nan"), "t": float("nan"), "nF": int(f.sum()), "nA": int(a.sum())}
    B, G = SQ.onehot(blk[u])
    D, se, t = SQ.wdiff(y[u], f[u][None, :], a[u][None, :], None, B)
    return {"D": float(D[0]), "se": float(se[0]), "t": float(t[0]), "nF": int(f.sum()), "nA": int(a.sum()), "G": int(G),
            "mF": float(y[f].mean()), "mA": float(y[a].mean())}


# ============================================================================ the stream frame
def design(S: dict) -> dict:
    """Per-trade design columns: segment, closed, 30-day block / week from the segment start, day index within the segment."""
    e = S["entry_ms"].astype(np.int64)
    seg = np.where(e < BS.CUT, "IS", "HO")
    d_abs = e // DAY
    lo = np.where(seg == "IS", SEGS["IS"][0], SEGS["HO"][0]) // DAY
    blk = (d_abs - lo) // BLOCK_D
    wk = (d_abs - lo) // WEEK_D
    day = np.zeros(len(e), np.int64)
    nd = {}
    for sg in SEG_LIST:
        m = seg == sg
        d0 = int(d_abs[m].min())
        day[m] = d_abs[m] - d0
        nd[sg] = int(d_abs[m].max() - d0 + 1)
    return {"seg": seg, "closed": S["exit_i"] < INF, "blk": blk, "wk": wk, "day": day, "nd": nd}


def load_rows() -> list[dict]:
    return json.loads(CLUS.read_text(encoding="utf-8"))["rows"]


def universe(rows: list[dict], S: dict) -> list[str]:
    u = set(S["symbol"].tolist())
    for r in rows:
        for p in (PART, PART_ARM):
            u |= set((r["parts"].get(p) or {}).get("members", {}).keys())
    u.discard("BTCUSDT")
    return sorted(u)


def frame(S: dict, rows: list[dict], SG: np.ndarray | None = None, times: np.ndarray | None = None, usyms: list[str] | None = None) -> dict:
    """Trade -> (origin q, universe column j, time row tau) and the real code tables; SG from the caller (premise computes it)."""
    from ai_trader.research.clusrisk import common as CR

    usyms = usyms or universe(rows, S)
    ux = {s: i for i, s in enumerate(usyms)}
    org = np.asarray([int(r["origin_ms"]) for r in rows], np.int64)
    e = S["entry_ms"].astype(np.int64)
    q = np.searchsorted(org, e, side="right") - 1
    j = np.asarray([ux.get(s, -1) for s in S["symbol"]], np.int64)
    if times is None:
        times = np.unique(e)
    tau = np.searchsorted(times, e)
    T = {p: CR.id_table(rows, usyms, p) for p in (PART, PART_ARM)}
    return {"q": q, "j": j, "tau": tau, "T": T, "usyms": usyms, "times": times, "SG": SG,
            "symcode": np.unique(S["symbol"], return_inverse=True)[1]}


def sign_table(usyms: list[str], times: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """SG[time, coin] = sign of each universe coin's trailing 30-day return at each entry instant (casclong/by1h, read only)."""
    SG = np.full((len(times), len(usyms)), INVALID, np.int8)
    missing = []
    for k, s in enumerate(usyms):
        b = SQ.read_bars(s)
        if b is None:
            missing.append(s)
            continue
        v = b["valid"]
        SG[:, k] = trailing_sign(b["ts"][v], b["close"][v], times)
        if k % 100 == 0:
            log(f"[signs] {k}/{len(usyms)}")
    return SG, missing


# ============================================================================ book (edge20.book via bybook, frozen)
def rsig(S: dict) -> np.ndarray:
    """Signal R per trade: net R; the last close's mark (m2m_r) for trades open at the data end (SPECLIQ's book convention)."""
    closed = S["exit_i"] < INF
    m2m = np.asarray([np.nan if v is None else float(v) for v in S["m2m_r"]], float)
    return np.nan_to_num(np.where(closed, S["R"], m2m))


def book_diff(S: dict, rank_b: np.ndarray, slots: int, rs: np.ndarray, grids: dict, base: dict | None = None,
              entry: np.ndarray | None = None, exit_: np.ndarray | None = None, rank_base: np.ndarray | None = None) -> dict:
    """Daily (breadth book - first-come book) R per segment. base: precomputed {'cd', 'adm', 'days'} of the first-come book (the
    real one) or None to run it here on the same (possibly replayed) entries with rank_base as its tie rule."""
    from ai_trader.research.bybook import common as BB

    if base is None:
        cd0 = BB.candidates(S, entry, exit_, rank_base)
        a0 = BB.run_book(cd0, slots)["admitted"]
        base = {"cd": cd0, "adm": a0, "days": {sg: SQ.book_days(cd0, a0, rs, *grids[sg]) for sg in SEG_LIST}}
    cd1 = BB.candidates(S, entry, exit_, rank_b)
    a1 = BB.run_book(cd1, slots)["admitted"]
    out = {}
    for sg in SEG_LIST:
        d1 = SQ.book_days(cd1, a1, rs, *grids[sg])
        out[sg] = {"dd": d1 - base["days"][sg], "r1": d1, "r0": base["days"][sg]}
    out["adm1"] = set(cd1["idx"][a1].tolist())
    out["adm0"] = set(base["cd"]["idx"][base["adm"]].tolist())
    return out


def real_base(S: dict, slots: int, rs: np.ndarray, grids: dict) -> dict:
    from ai_trader.research.bybook import common as BB

    cd0 = BB.candidates(S)
    a0 = BB.run_book(cd0, slots)["admitted"]
    return {"cd": cd0, "adm": a0, "days": {sg: SQ.book_days(cd0, a0, rs, *grids[sg]) for sg in SEG_LIST}}


def replay_entries(S: dict, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """bybook.common.replay_world's arrival null (each entry moved to a random 4h close of its own UTC day, exit moved with it,
    open trades stay open) returning the moved entries / exits and a random tie permutation (so both books see the same world)."""
    e = S["entry_ms"].astype(np.int64)
    ne = (e // DAY) * DAY + H4 * rng.integers(0, 6, size=len(e))
    x = S["exit_i"]
    nx = np.where(x == INF, INF, x + (ne - e))
    return ne, nx, rng.permutation(len(e))


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/clusbr" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/clusbr/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def gate() -> dict:
    """RB-1: BYSTREAM's gate, then CLUSBR's premise all_pass with its inputs unchanged."""
    BS.gate()
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CLUSBR: premise.json missing (run clusbr.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"CLUSBR: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"CLUSBR: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ captured appends, ledger counts
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    import os
    import tempfile

    root = Path(os.environ.get("CLUSBR_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "clusbr_ledger_root"))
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
