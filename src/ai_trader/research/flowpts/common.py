"""FLOWPTS shared pieces (IDEATION-24 2027-01-02c, commit 53d0c0d, programme 4 CHREST part 1; charter v4): the challenge card's four
flow points (F_imb, F_cvd, F_large, F_liq) rebuilt with the desk's frozen functions, the placebo bank, lines, guarded writes, the RB-1
gate and the captured appends.

Ids: D-FLOWPTS-P (premise, descriptive) and MEC-FLOWPTS-R72-F (mechanical, forward, prior 0.167: at the 4h closes of open spec A
positions >= 24 h old on EDGE20's frozen 2027 Bybit stream, 2027-01-04 .. 07-01, mean R72 of states where any flow point is on - mean
R72 of states where none is on < 0).

The card rule as coded (src/ai_trader/desk/challenge.py, challenge3d.v1, read only, imported):
  Data.flow_1m      the lake's Bybit linear 1 m rows (flow_1m for compacted days, flow_3s aggregated to 1 m otherwise) with
                    known_ts <= as_of and event_ts in [as_of - 72 h, as_of]: event_ts, close, b (buy notional), s (sell notional),
                    big (max trade x close).
  Data.liquidations the lake's Bybit liquidations (known_ts <= as_of), de-duplicated on (symbol, event_ts, side, price, size).
  flow_features     imbalance per 4 / 24 / 72 h window with its coverage (minutes / 60 h); hourly CVD; cvd_div = a new 24 h price
                    extreme in the trade's favour without a new CVD extreme (>= 6 hours in the last 24 h, >= 12 before); large-print
                    imbalance over the last 24 h of minutes whose largest trade is >= the 72 h p95 (>= 60 minutes with a big value).
  liq_features      own / other = 24 h liquidated notional of positions on our side / the other side (0 / 0 when none recorded).
  build_card        when the 24 h flow coverage is < 0.5, imb_24h / cvd_div / large_imb are set to None (not scored).
  score_points      F_imb = 1 iff imb_24h x side < -0.03; F_cvd = 1 iff cvd_div; F_large = 1 iff large_imb x side < -0.10;
                    F_liq = 1 iff own > 2 x other and own > 0 (the D-CH-FLIQ arm adds own >= USD 5,000).

History and forward construction: per symbol, the frozen Data.flow_1m / Data.liquidations are called once over the whole window
(as of the read instant), and the card's window at each 4h close t is cut from them: 1 m candles with event_ts in (t - 72 h, t - 1 min]
(candles closed by t; the recorder's flush latency of seconds is ignored and late revisions are taken at their final value, disclosed)
and liquidations with known_ts <= t. Each state's points come from challenge.flow_features / liq_features / score_points, with
build_card's coverage rule. A state is scored only when its 24 h flow coverage is >= 0.5 (otherwise 'not scored', excluded).

Inputs are read-only: the lake (flow_1m, flow_3s, liquidations, Bybit bars), EDGE20's frozen 2027 stream (edge20.later), OIEXH's frozen
state / R72 / contrast functions, the desk's challenge module and data/desk/challenge/forward.jsonl. Derived data go to
data/research/flowpts/ (guarded, < 20 MB). Nothing is downloaded or deleted; no lake write; config/, crates/, desk code, desk loops,
the engine and gates are read at most. Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research.edge19 import common as E19
from ai_trader.research.edge20 import common as E20
from ai_trader.research.oiexh import common as O

jsonable = E19.jsonable
sha_file = E19.sha_file
origin_text = E19.origin_text
ms = E20.ms
iso = E20.iso
contrast_blocks = O.contrast_blocks
contrast_t = O.contrast_t
state_idx = O.state_idx
r72 = O.r72

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "flowpts"
CAP = OUT / "append"
VERSION = "flowpts.v1"
PROGRAMME = "FLOWPTS"
SEED = 20270204
DAY, H1, H4 = E20.DAY, E20.H1, E20.H4
MIN1 = 60_000
CARD_ROWS = ROOT / "data" / "desk" / "challenge" / "forward.jsonl"
FLOW_KEYS = ("F_imb", "F_cvd", "F_large", "F_liq")
LIQ_FLOOR_USD = 5_000.0                         # D-CH-FLIQ arm
COV_MIN = 0.5                                   # build_card: 24 h coverage below this -> flow not scored
WIN_H = 72                                      # the card's flow window
# the placebo bank: flow points per (symbol, 4h close, side) over the 2026-11 .. 12 flow series (frozen at the premise)
BANK_FROM = ms(2026, 11, 10)                    # first 4h close with 72 h of flow behind it (flow_1m / flow_3s start 2026-11-07)
BANK_TO = ms(2027, 1, 1)                        # last close < this
NA, OFF, ON = 0, 1, 2

FAMILY = {"D-FLOWPTS-P": "DESKAUD", "MEC-FLOWPTS-R72-F": "DESKAUD"}
LEDGER = {"DESKAUD": "FORECAST"}
PRIOR = {"MEC-FLOWPTS-R72-F": 0.167}


def t_floor(G: int, q: float = 0.95) -> float:
    """Student t quantile with G - 1 degrees of freedom (the CR1 t's small-G reference), used as a floor for the lines."""
    from scipy import stats

    return float(stats.t.ppf(q, max(G - 1, 1)))


def lines(fams: dict[str, np.ndarray], G: int) -> dict:
    """The registered read-time lines: lo = min(smallest q05 over the families, -t_{G-1}(0.95)); hi = max(largest q95, +t_{G-1}(0.95))."""
    fin = {k: np.asarray(v, float)[np.isfinite(np.asarray(v, float))] for k, v in fams.items()}
    fin = {k: v for k, v in fin.items() if len(v)}
    fl = t_floor(G)
    lo = min([float(np.percentile(v, 5)) for v in fin.values()] + [-fl])
    hi = max([float(np.percentile(v, 95)) for v in fin.values()] + [fl])
    return {"lo": lo, "hi": hi, "t_floor": fl, "family_q05_q95": {k: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for k, v in fin.items()},
            "n": {k: int(len(v)) for k, v in fin.items()}}


# ============================================================================ the card's flow points (frozen functions)
def _pl_frame(rows):
    import polars as pl

    return rows if isinstance(rows, pl.DataFrame) else pl.DataFrame(rows)


def points_at(m1, liq, t: datetime, side: int, liq_floor: float | None = None) -> dict:
    """The four flow points at as_of t for `side`, exactly as build_card feeds score_points: m1 = the card's 1 m frame (event_ts, close,
    b, s, big) already cut to the 72 h window; liq = liquidation rows (event_ts, side, price, size, known_ts) or None. Returns
    {'pts': {key: 0 / 1} (keys present only when scored), 'scored': bool (24 h coverage >= 0.5), 'cov24', 'own', 'other'}."""
    from ai_trader.desk import challenge as CH

    fl = CH.flow_features(m1, t, side)
    lq = CH.liq_features(liq, t, side)
    w24 = fl.get("windows", {}).get("24h") or {}
    feats = {"side": side, "imb_24h": w24.get("imbalance"), "cvd_div": fl.get("cvd_div"), "large_imb": (fl.get("large") or {}).get("imbalance_24h"),
             "liq_own_24h": lq.get("own_24h"), "liq_other_24h": lq.get("other_24h")}
    cov = w24.get("coverage", 0)
    scored = bool(w24) and cov is not None and cov >= COV_MIN
    if w24.get("coverage", 0) is not None and w24.get("coverage", 0) < COV_MIN:
        for k in ("imb_24h", "cvd_div", "large_imb"):
            feats[k] = None
    p = CH.score_points(feats)
    pts = {k: int(p[k]["pts"]) for k in FLOW_KEYS if k in p}
    if liq_floor is not None and "F_liq" in pts:
        own = float(lq.get("own_24h") or 0.0)
        pts["F_liq"] = int(pts["F_liq"] == 1 and own >= liq_floor)
    return {"pts": pts, "scored": scored, "cov24": cov, "own": lq.get("own_24h"), "other": lq.get("other_24h")}


def any_on(pts: dict) -> bool:
    return any(pts.get(k, 0) == 1 for k in FLOW_KEYS)


def load_symbol(data, sym: str, start: datetime, as_of: datetime):
    """The frozen Data.flow_1m / Data.liquidations for one symbol over [start, as_of] (as of as_of): (m1 frame or None, liq or None)."""
    fl = data.flow_1m([sym], start, as_of, cache=None).get(sym)
    lq = data.liquidations([sym], start, as_of, cache=None).get(sym)
    return fl, lq


def window(m1, liq, t: datetime):
    """The card's window at as_of t cut from whole-window frames: 1 m candles with event_ts in (t - 72 h, t - 1 min] and liquidations
    with event_ts in (t - 72 h, t] (liq_features itself keeps known_ts <= t)."""
    import polars as pl

    w = None
    if m1 is not None and m1.height:
        w = m1.filter((pl.col("event_ts") > t - timedelta(hours=WIN_H)) & (pl.col("event_ts") <= t - timedelta(minutes=1)))
    q = None
    if liq is not None and liq.height:
        q = liq.filter((pl.col("event_ts") > t - timedelta(hours=WIN_H)) & (pl.col("event_ts") <= t))
    return w, q


def series_points(data, sym: str, closes_ms: np.ndarray, sides=(1, -1), liq_floor: float | None = LIQ_FLOOR_USD, as_of: datetime | None = None) -> dict:
    """Flow points of `sym` at every 4h close in closes_ms for each side: {side: {'F': codes NA / OFF / ON (any point on, as coded),
    'F_floor': the same with the F_liq floor, key: 0 / 1 / -1 (not scored) per point, 'cov24': coverage}}."""
    closes_ms = np.asarray(closes_ms, np.int64)
    out = {sd: {"F": np.full(len(closes_ms), NA, np.int8), "F_floor": np.full(len(closes_ms), NA, np.int8), "cov24": np.full(len(closes_ms), np.nan),
                **{k: np.full(len(closes_ms), -1, np.int8) for k in FLOW_KEYS}} for sd in sides}
    if len(closes_ms) == 0:
        return out
    t0 = datetime.fromtimestamp(int(closes_ms.min()) / 1000, UTC) - timedelta(hours=WIN_H + 1)
    t1 = as_of or datetime.fromtimestamp(int(closes_ms.max()) / 1000, UTC)
    m1, liq = load_symbol(data, sym, t0, t1)
    for i, tm in enumerate(closes_ms):
        t = datetime.fromtimestamp(int(tm) / 1000, UTC)
        w, q = window(m1, liq, t)
        for sd in sides:
            r = points_at(w, q, t, sd)
            o = out[sd]
            o["cov24"][i] = r["cov24"] if r["cov24"] is not None else np.nan
            if not r["scored"]:
                continue
            for k in FLOW_KEYS:
                o[k][i] = r["pts"].get(k, -1)
            o["F"][i] = ON if any_on(r["pts"]) else OFF
            fl_pts = dict(r["pts"])
            if liq_floor is not None and "F_liq" in fl_pts:
                fl_pts["F_liq"] = int(fl_pts["F_liq"] == 1 and float(r["own"] or 0.0) >= liq_floor)
            o["F_floor"][i] = ON if any_on(fl_pts) else OFF
    return out


# ============================================================================ the placebo bank and its day-shift mapping (pure)
def bank_grid() -> np.ndarray:
    return np.arange(BANK_FROM, BANK_TO, H4, dtype=np.int64)


def bank_index(t_ms: np.ndarray, k_days: int, grid0: int = BANK_FROM, n_days: int | None = None) -> np.ndarray:
    """Index into the bank grid of a state at t shifted by k whole days, circular over the bank's days (same 4h slot of the day)."""
    nd = n_days if n_days is not None else int((BANK_TO - BANK_FROM) // DAY)
    t = np.asarray(t_ms, np.int64)
    day = (t // DAY - grid0 // DAY + int(k_days)) % nd
    slot = (t % DAY) // H4
    return (day * 6 + slot).astype(np.int64)


def placebo_labels(bank: dict, sym_names: list[str], sym: np.ndarray, side: np.ndarray, t: np.ndarray, k_days: int, key: str = "F") -> np.ndarray:
    """Placebo flow label of each state from the bank (codes NA / OFF / ON): the bank's label of the same symbol and side at the state's
    4h slot shifted by k whole days. NA when the symbol is not in the bank."""
    out = np.full(len(t), NA, np.int8)
    ix = bank_index(t, k_days)
    for n_s, s in enumerate(sym_names):
        b = bank.get(s)
        if b is None:
            continue
        m = sym == n_s
        for sd in (1, -1):
            mm = m & (side == sd)
            if mm.any():
                out[mm] = np.asarray(b[str(sd)][key], np.int8)[ix[mm]]
    return out


def repair_t(t: np.ndarray, lab: np.ndarray, y: np.ndarray, blk: np.ndarray, G: int, B_days: float, n_grid: int = 400) -> np.ndarray:
    """TSTOPX-style circular re-pairing of y (time order) against the real labels; the CR1 t of every admissible shift on a grid (>= 95 %
    of re-paired states >= B days apart)."""
    o = np.argsort(t, kind="stable")
    tt, ll, yy, bb = t[o], lab[o], y[o], blk[o]
    n = len(tt)
    if n < 10:
        return np.zeros(0)
    out = []
    for m in np.unique(np.linspace(1, n - 1, min(n_grid, n - 1)).astype(int)):
        if (np.abs(np.roll(tt, -m) - tt) >= B_days * DAY).mean() < 0.95:
            continue
        cb = contrast_blocks(bb, ll, np.roll(yy, -m), G, ON, OFF)
        out.append(float(contrast_t(*cb)[1][0]))
    return np.asarray(out)


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/flowpts" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/flowpts/)")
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
    """RB-1: refuse to read before premise.json exists with every check passed and the frozen bank unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("FLOWPTS: premise.json missing (run D-FLOWPTS-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"FLOWPTS: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256_frozen") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"FLOWPTS: frozen input {rel} changed since the premise (RB-1)")
    return pr


def desk_data():
    """challenge.Data on the repo root with a client that refuses every HTTP call (only the lake loaders are used)."""
    from ai_trader.desk import challenge as CH

    class _NoHttp:
        last_known = None

        def __getattr__(self, name):
            raise RuntimeError("FLOWPTS: no exchange calls")

    d = CH.Data.__new__(CH.Data)
    d.root, d.http, d.by, d._lake, d.lq_dir, d.errors = ROOT, _NoHttp(), _NoHttp(), None, None, []
    return d


def lake_limits(data) -> None:
    data.lake.con.execute("SET threads = 1")
    data.lake.con.execute("SET memory_limit = '500MB'")


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("FLOWPTS",)) -> dict:
    """ai_trader.research.diary.entry, then only this entry's block and index line are captured (LF) for the commit on origin's blob."""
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
    head = f"## {row['ts'][11:16]} UTC [{kind}] {title}".encode()
    i = b_md.find(head)
    if i < 0:
        raise RuntimeError("diary capture: own entry not found; stop and rebuild by hand")
    j = b_md.find(b"\n## ", i + 1)
    blk = b_md[i:] if j < 0 else b_md[i:j + 1]
    lines_ = [ln for ln in b_ix.splitlines(keepends=True) if json.loads(ln).get("ts") == row["ts"] and json.loads(ln).get("title") == title]
    if len(lines_) != 1:
        raise RuntimeError("diary capture: own index line not found exactly once; stop and rebuild by hand")
    _append(f"{md.name}.append", blk)
    _append("index.jsonl.append", lines_[0])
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
    root = Path(os.environ.get("FLOWPTS_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "flowpts_ledger_root"))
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


_ = math  # noqa: F841
