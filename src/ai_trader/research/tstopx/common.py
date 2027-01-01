"""TSTOPX shared pieces (IDEATION-21 2027-01-01a, commit eb92584, programme 3 TSTOPX; charter v4): constants, the l - w statistic
and its circular-shift rank-world null, the conditional time stop, the recycling book's exits, guarded writes, the RB-1 gate and the
captured appends.

Ids: D-TSTOPX-P (premise, descriptive), D-SLOTBIND (exact check, descriptive: slot occupancy and refusals per exit rule),
MEC-TSTOP-R72SIGN (mechanical, prior 0.26: is a spec A trade under water at 72 h usually a loser?), OVL-TSTOPCOND-WS16 (overlay,
prior 0.03: exit at 72 h only if under water), OVL-TSTOPSLOT-WS16 (overlay, prior 0.03: time stops that recycle slots in the 3-slot
book) and, where the premise's holdout power is below 0.5, their IP-1 later reads.

Inputs are read-only: EDGE20's frozen stream and book (edge20.book: STOPBN's Binance universe-L stream walked by TSTOP's frozen
Stepper walk at k 4.0; edge20.book.time_stop_exit / time_stop_r; edge20.book.run_book / Classes), EDGE20's frozen reading
(edge20.common.boot_worlds / t_stat / design_thresholds), TSTOP's frozen rank scores (tstop.core.rank_scores) and stored parent
outputs (data/research/edge20/*.json, data/research/tstop/res_bn.json) for RB-1. Frozen / pinned code is imported, never edited.
Derived data go to data/research/tstopx/ (guarded, < 20 MB). Nothing is downloaded or deleted; no lake write; config/, crates/,
desk loops, the engine, gates, the live time stops and the stop cap are read at most. Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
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
t_stat = E20.t_stat
boot_worlds = E20.boot_worlds
design_thresholds = E20.design_thresholds
block_ids = E20.block_ids
ms = E20.ms
iso = E20.iso

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tstopx"
CAP = OUT / "append"
VERSION = "tstopx.v1"
PROGRAMME = "TSTOPX"
SEED = 20270121
DAY, H1, H4 = E20.DAY, E20.H1, E20.H4
ERAS, SEGS, CUT, BN_END = E20.ERAS, E20.SEGS, E20.CUT, E20.BN_END
IS = ("E1", "E2", "E3")
TS_H = 72.0
MARK_ARMS = (48.0, 120.0)                       # MEC / COND arms (ideation)
U_DEEP = -0.5                                   # arm: u at R < -0.5
BACKSTOPS = (900.0, 1200.0)                     # OVL-TSTOPSLOT labelled post hoc arms (TSTOP's seen winners' q75 / q90)
BLOCK_D = E20.BLOCK_D
SLOTS = E20.SLOTS

# MEC-TSTOP-R72SIGN
LW_MIN = 0.20                                   # H1's fixed floor on l - w
LW_ALT = 0.30                                   # pre-stated effect for IP-1 power (ideation: true 0.30 per era)
WORLD_B = (30, 90)                              # circular-shift worlds: minimum calendar separation of re-paired trades (days)
WORLD_CHECK = 60                                # out-of-design verification world
P_GRID = (0.3, 0.5, 0.7)                        # null shares of u (the real share is masked; the widest thresholds are used)
SEP_SHARE = 0.95                                # a shift is admissible when >= 95 % of re-paired trades are >= B days apart
N_WORLD = 2000
# OVL-TSTOPCOND-WS16 (EDGE20's thresholds, reproduced) and OVL-TSTOPSLOT-WS16
COND_EFFECT = 0.10                              # pre-stated effect for IP-1 power: +-0.10 R per trade
SLOT_EFFECT = 0.05                              # pre-stated effect for IP-1 power: +-0.05 R per book day
N_WORLD_SLOT = 1000

FAMILY = {"D-TSTOPX-P": "DESKAUD", "D-SLOTBIND": "DESKAUD", "MEC-TSTOP-R72SIGN": "DESKAUD", "OVL-TSTOPCOND-WS16": "TRISK",
          "OVL-TSTOPSLOT-WS16": "TRISK", "MEC-TSTOP-R72SIGN-L": "DESKAUD", "OVL-TSTOPCOND-WS16-L": "TRISK", "OVL-TSTOPSLOT-WS16-L": "TRISK"}
PRIOR = {"MEC-TSTOP-R72SIGN": 0.26, "OVL-TSTOPCOND-WS16": 0.03, "OVL-TSTOPSLOT-WS16": 0.03, "MEC-TSTOP-R72SIGN-L": 0.26,
         "OVL-TSTOPCOND-WS16-L": 0.03, "OVL-TSTOPSLOT-WS16-L": 0.03}
KIND = {"MEC-TSTOP-R72SIGN": "mechanical", "OVL-TSTOPCOND-WS16": "overlay", "OVL-TSTOPSLOT-WS16": "overlay"}


# ============================================================================ pure pieces (unit-tested)
def lw(u: np.ndarray, win: np.ndarray) -> float | None:
    """l - w: share of eventual losers with u = 1 minus share of eventual winners with u = 1 (None if a group is empty)."""
    u, win = np.asarray(u, bool), np.asarray(win, bool)
    if win.all() or (~win).all():
        return None
    return float(u[~win].mean() - u[win].mean())


def admissible_shifts(day: np.ndarray, B: int, share: float = SEP_SHARE) -> tuple[np.ndarray, int]:
    """Circular shifts k (1 .. n-1) of trades in entry order such that >= `share` of the pairs (i, i + k mod n) are at least B_eff
    calendar days apart on the era's circular day span; B_eff = min(B, span // 4). Returns (shifts, B_eff)."""
    day = np.asarray(day, np.int64)
    n = len(day)
    span = int(day.max() - day.min() + 1) if n else 0
    b = int(min(B, span // 4))
    ks = []
    for k in range(1, n):
        dd = np.abs(day - np.roll(day, -k))
        circ = np.minimum(dd, span - dd)
        if np.mean(circ >= b) >= share:
            ks.append(k)
    return np.asarray(ks, np.int64), b


def shift_null(win: np.ndarray, score_fn, day: np.ndarray, B: int, p, n_world: int, rng) -> dict:
    """l - w over circular-shift rank worlds: the outcome labels stay on the real trades; the u-scores (uniform rank scores from
    score_fn(rng), real serial / same-day dependence, no location) are re-paired by an admissible circular shift k; u* = score <
    p (p a float: the null at share p; p a pair (p_loser, p_winner): a planted alternative)."""
    ks, b = admissible_shifts(day, B)
    win = np.asarray(win, bool)
    n = len(win)
    if len(ks) == 0:
        return {"stats": np.asarray([]), "B_eff": b, "n_shifts": 0}
    out = np.empty(n_world)
    idx = np.arange(n)
    for w in range(n_world):
        s = score_fn(rng)[(idx + int(ks[rng.integers(0, len(ks))])) % n]
        thr = np.where(win, p[1], p[0]) if isinstance(p, tuple) else p
        out[w] = lw(s < thr, win)
    return {"stats": out, "B_eff": b, "n_shifts": int(len(ks))}


def mec_cell(x: float | None, thr: dict, nulls: list[np.ndarray]) -> dict:
    """MEC-TSTOP-R72SIGN's registered rule: pass iff l - w > max(0.20, hi); contra iff l - w < lo; p_hi / p_lo = the largest over
    the null samples of P(null >= x) / P(null <= x) (+1 rule)."""
    if x is None or not np.isfinite(x):
        return {"lw": None, "pass": False, "contra": False}
    ph = max(float((1 + np.sum(z >= x)) / (len(z) + 1)) for z in nulls)
    pl = max(float((1 + np.sum(z <= x)) / (len(z) + 1)) for z in nulls)
    return {"lw": float(x), "hi": thr["hi"], "lo": thr["lo"], "floor": LW_MIN, "p_hi": ph, "p_lo": pl,
            "pass": bool(x > max(LW_MIN, thr["hi"])), "contra": bool(x < thr["lo"])}


def t_cell(D: float, t: float, thr: dict, tnulls: list[np.ndarray]) -> dict:
    """EDGE20's registered reading: pass iff D > 0 and t > hi; contra iff D < 0 and t < lo; p against the stored null t samples."""
    ph = max(float((1 + np.sum(x[np.isfinite(x)] >= t)) / (np.isfinite(x).sum() + 1)) for x in tnulls)
    pl = max(float((1 + np.sum(x[np.isfinite(x)] <= t)) / (np.isfinite(x).sum() + 1)) for x in tnulls)
    return {"D": float(D), "t": float(t), "hi": thr["hi"], "lo": thr["lo"], "p_hi": ph, "p_lo": pl,
            "pass": bool(D > 0 and t > thr["hi"]), "contra": bool(D < 0 and t < thr["lo"])}


def cond_r(r_sig: float | None, r_mark: float | None, fired: bool, cut: float = 0.0) -> float | None:
    """Conditional time stop: exit at the mark only if the trade is still open there and its open net R < cut; else the signal
    exit's R (unchanged)."""
    if fired and r_mark is not None and r_mark < cut:
        return float(r_mark)
    return None if r_sig is None else float(r_sig)


def exit_times(paths: dict, trades: list[dict], H: float | None, cond: dict | None = None) -> np.ndarray:
    """Exit time per trade (int64 ms; INF for a position open at the data end) under the signal exit (H None) or an H-hour time
    stop (edge20.book.time_stop_exit: the 4h close at entry + H, unless the trade's own exit came first). cond: {i: bool} whether
    trade i's time stop applies (conditional stop); trades not in cond keep their own exit."""
    from ai_trader.research.edge20 import book as B

    out = np.empty(len(trades), np.int64)
    for i, t in enumerate(trades):
        own = B.INF if t.get("exit_ms") is None else int(t["exit_ms"])
        out[i] = own
        if H is None or (cond is not None and not cond.get(i, False)):
            continue
        ts = paths[t["symbol"]]["ts"]
        j = B.time_stop_exit(ts, t["entry_ms"], t.get("exit_ms"), H)
        if j is not None:
            out[i] = int(ts[j]) + H1
    return out


def hours_full(entry: np.ndarray, exit_: np.ndarray, adm: np.ndarray, lo: int, hi: int, slots: int = SLOTS) -> dict:
    """Share of the era's hours [lo, hi) with `slots` positions open, and the mean open count (admitted positions, [entry, exit))."""
    grid = np.arange(lo, hi, H1, dtype=np.int64)
    e, x = entry[adm], exit_[adm]
    opened = np.searchsorted(np.sort(e), grid, side="right") - np.searchsorted(np.sort(x), grid, side="right")
    return {"share_full": float(np.mean(opened >= slots)), "mean_open": float(opened.mean()), "hours": int(len(grid))}


def block_vec(entry: np.ndarray, R0: np.ndarray, adm0: np.ndarray, R1: np.ndarray, adm1: np.ndarray, seg: str) -> dict:
    """Every 30-day block of the era (empty included): d = (arm 1 - arm 0) net R sums of admitted trades with finite R entered in
    the block; w = the block's days (the last may be partial). D = sum d / sum w = S_1 - S_0 (R per day)."""
    lo, hi = ERAS[seg]
    end = min(hi, BN_END)
    nb = int(np.ceil((end - lo) / DAY / BLOCK_D))
    m = (entry >= lo) & (entry < hi)
    b = block_ids(entry, lo)
    d = np.zeros(nb)
    m1 = m & adm1 & np.isfinite(R1)
    m0 = m & adm0 & np.isfinite(R0)
    np.add.at(d, b[m1], R1[m1])
    np.add.at(d, b[m0], -R0[m0])
    w = np.full(nb, float(BLOCK_D))
    w[-1] = (end - lo) / DAY - BLOCK_D * (nb - 1)
    days = (end - lo) / DAY
    return {"d": d, "w": w, "S0": float(R0[m0].sum() / days), "S1": float(R1[m1].sum() / days), "n0": int(m0.sum()), "n1": int(m1.sum()), "days": days}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/tstopx" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tstopx/)")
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
        raise SystemExit("TSTOPX: premise.json missing (run the premise D-TSTOPX-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"TSTOPX: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"TSTOPX: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TSTOPX",)) -> dict:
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
    root = Path(os.environ.get("TSTOPX_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "tstopx_ledger_root"))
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
