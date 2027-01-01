"""FCROWD shared pieces (IDEATION-21 2027-01-01a, commit eb92584, programme 7 FCROWD; charter v4): constants, point-in-time
funding, the card's P_funding trigger replica (checked against the desk's frozen challenge.funding_features / score_points),
per-trade exit marks with funding paid, guarded writes, the RB-1 gate and the captured appends.

Ids: D-FCROWD-P (premise, descriptive), OVL-FCROWD-EXIT-WS16 (overlay, prior 0.03: exit an open spec A trade at the first 4h close
at which the card's P_funding point fires on its side, vs the signal exit, identical entries) and, where the premise's holdout power
is below 0.5, its IP-1 later read OVL-FCROWD-EXIT-WS16-L.

The card rule as coded (src/ai_trader/desk/challenge.py, challenge3d.v1, read only): Data.funding fetches the LAST 200 Bybit funding
prints (desk.public.Bybit.funding_history, limit 200); funding_features keeps prints with event_ts <= as_of and known_ts <= as_of and
event_ts > as_of - 90 d (>= 5 prints), pct = round(share of kept prints with rate <= the last print, 3); score_points: P_funding = 1
iff (long and pct >= 0.90) or (short and pct <= 0.10). So the effective window is min(200 prints, 90 days): 66.3 days on an 8 h
interval, 33.2 days on 4 h (the stored cards' window_days), not 90 days; ties count as <= (a run of prints at the 0.01 % base rate
puts the last print at p100).

History proxy (ideation PS-1 proxy rule (b)): Binance funding (data/research/relx/binance_funding to 2026-11-30 +
binance_funding_rest from 2026-12-01; each symbol's own interval). Point in time: a print is known at max(calc_ts, ts + 1 ms), so a
print settling at a 4h close is not used at that close (known only after settlement).

Inputs are read-only: EDGE20's frozen stream (edge20.book.stream / walk), the desk's challenge module (imported, never edited),
relx funding files, allperp Bybit funding (RB-1 on stored cards), data/desk/challenge/*.json (stored cards). Derived data go to
data/research/fcrowd/ (guarded, < 20 MB). Nothing is downloaded or deleted; no lake write; config/, crates/, desk code, desk loops,
the engine and gates are read at most. Principle 1: no LLM decision is evaluated (a mechanical card point on a mechanical stream).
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
OUT = ROOT / "data" / "research" / "fcrowd"
CAP = OUT / "append"
VERSION = "fcrowd.v1"
PROGRAMME = "FCROWD"
SEED = 20270127
DAY, H1, H4 = E20.DAY, E20.H1, E20.H4
ERAS, SEGS, CUT, BN_END = E20.ERAS, E20.SEGS, E20.CUT, E20.BN_END
IS = ("E1", "E2", "E3")
BLOCK_D = E20.BLOCK_D
FUND_DIR = ROOT / "data" / "research" / "relx" / "binance_funding"
FUND_REST = ROOT / "data" / "research" / "relx" / "binance_funding_rest"
BYBIT_FUND = ROOT / "data" / "research" / "allperp" / "funding"
CARD_DIR = ROOT / "data" / "desk" / "challenge"
CARD_PRINTS = 200                               # desk.challenge.Data.funding -> Bybit funding_history(limit 200)
WIN_DAYS = 90.0                                 # challenge.funding_features' event_ts filter
MIN_PRINTS = 5
TIGHT_K = 2.0                                   # arm: stop moved to 2 sigma_4h at the trigger (only if tighter)
# PS-1(d) placebo-structure worlds: each symbol's trigger series shifted in time by a whole number of days (same shift for every
# symbol in a world), |shift| >= 90 days, circular over the symbol's funding span; the placebo d's are centred per era.
N_PLACEBO = 40
PLACEBO_MIN_D = 90
N_BOOT_PLACEBO = 250
EFFECTS = (0.05, 0.10, 0.25, 0.50)              # IP-1 effects (R per trade); the ideation's MDE is D about -0.05 R (rule wins); 0.25 / 0.50 context (EDGE20-sized)
EFFECT_PRESTATED = 0.05

FAMILY = {"D-FCROWD-P": "DESKAUD", "OVL-FCROWD-EXIT-WS16": "TRISK", "OVL-FCROWD-EXIT-WS16-L": "TRISK"}
PRIOR = {"OVL-FCROWD-EXIT-WS16": 0.03, "OVL-FCROWD-EXIT-WS16-L": 0.03}
KIND = {"OVL-FCROWD-EXIT-WS16": "overlay"}


# ============================================================================ funding (point in time)
def load_funding(sym: str) -> dict | None:
    """Binance prints for sym: event ts (settlement), known ts = max(calc_ts, ts + 1), rate, interval_h; sorted, de-duplicated."""
    import polars as pl

    fr = []
    for d in (FUND_DIR, FUND_REST):
        p = d / f"{sym}.parquet"
        if p.is_file():
            fr.append(pl.read_parquet(p).select("ts", "calc_ts", "interval_h", "rate"))
    if not fr:
        return None
    f = pl.concat(fr).unique("ts", keep="first").sort("ts")
    ts = f["ts"].to_numpy().astype(np.int64)
    known = np.maximum(f["calc_ts"].to_numpy().astype(np.int64), ts + 1)
    return {"ts": ts, "known": known, "rate": f["rate"].to_numpy().astype(float), "interval_h": f["interval_h"].to_numpy().astype(int)}


def pct_at(fu: dict, t_ms: np.ndarray, n_prints: int | None = CARD_PRINTS, win_days: float = WIN_DAYS) -> np.ndarray:
    """The card's funding percentile at each as_of in t_ms (replica of challenge.funding_features' pct on the last `n_prints`
    prints known at as_of, kept when event_ts > as_of - win_days, >= 5 kept; rounded to 3 decimals with Python's round). NaN when
    fewer than 5 prints. n_prints None = every known print (the ideation's literal 90-day window, an arm)."""
    t_ms = np.asarray(t_ms, np.int64)
    out = np.full(len(t_ms), np.nan)
    if fu is None or len(fu["ts"]) == 0:
        return out
    # prints are in event order; known ts is increasing in practice; use the count of prints with known <= as_of among a prefix
    kn = np.maximum.accumulate(fu["known"])
    j = np.searchsorted(kn, t_ms, side="right")                 # prints [0, j) known at as_of (and event_ts < as_of)
    lo_win = np.searchsorted(fu["ts"], t_ms - int(win_days * DAY), side="right")
    r = fu["rate"]
    for i in range(len(t_ms)):
        jj = int(j[i])
        if jj < MIN_PRINTS:
            continue
        a = max(int(lo_win[i]), 0 if n_prints is None else jj - n_prints, 0)
        if jj - a < MIN_PRINTS:
            continue
        w = r[a:jj]
        out[i] = round(float((w <= w[-1]).mean()), 3)
    return out


def crowded(pct: np.ndarray, side: int) -> np.ndarray:
    """score_points' P_funding = 1 on this side (challenge.FUND_PCT_HI / FUND_PCT_LO)."""
    from ai_trader.desk import challenge as CH

    p = np.asarray(pct, float)
    ok = np.isfinite(p)
    return ok & ((p >= CH.FUND_PCT_HI) if side > 0 else (p <= CH.FUND_PCT_LO))


def funding_cum_r(fu: dict | None, path: dict, tr: dict, t_end: np.ndarray, denom: float) -> np.ndarray:
    """Cumulative funding in R paid by the position from entry to each time in t_end: settlements s with entry < s <= t, each
    -side x rate x mark / denom (mark = close of the 1h bar ending at s, else the last close before it); denom = net_r's sizing
    denominator |entry - stop| + entry x round-trip cost."""
    t_end = np.asarray(t_end, np.int64)
    if fu is None:
        return np.zeros(len(t_end))
    e = int(tr["entry_ms"])
    i0 = int(np.searchsorted(fu["ts"], e, side="right"))
    i1 = int(np.searchsorted(fu["ts"], int(t_end.max()) if len(t_end) else e, side="right"))
    s = fu["ts"][i0:i1]
    if len(s) == 0:
        return np.zeros(len(t_end))
    ends = np.asarray(path["ts"], np.int64) + H1
    k = np.clip(np.searchsorted(ends, s, side="right") - 1, 0, len(ends) - 1)
    mark = np.asarray(path["c"], float)[k]
    pay = -int(tr["side"]) * fu["rate"][i0:i1] * mark / denom
    cum = np.r_[0.0, np.cumsum(pay)]
    return cum[np.searchsorted(s, t_end, side="right")]


def denom_r(tr: dict, costs: dict) -> float:
    c_in = (costs["maker"] + costs["peg_slip"]) / 1e4
    c_out = (costs["taker"] + costs["slip"]) / 1e4
    e = float(tr["entry"])
    return abs(e - float(tr["stop"])) + e * (c_in + c_out)


def trade_marks(tr: dict, d: dict, fu: dict | None, costs: dict) -> dict:
    """Per trade: the 4h closes strictly after entry and strictly before its own exit (all closes to the data end for an open
    trade), the net R of a taker exit at each (trend_sleeves.net_r) and the funding paid to each; the trade's own R with funding."""
    from ai_trader.agent.trend_sleeves import net_r

    cm = np.asarray(d["close_ms"], np.int64)
    own = None if tr.get("exit_ms") is None else int(tr["exit_ms"])
    t0 = int(np.searchsorted(cm, int(tr["entry_ms"]), side="right"))
    t1 = len(cm) if own is None else int(np.searchsorted(cm, own, side="left"))
    idx = np.arange(t0, max(t0, t1))
    side, e, st = int(tr["side"]), float(tr["entry"]), float(tr["stop"])
    px = np.asarray(d["close"], float)[idx]
    c_in = (costs["maker"] + costs["peg_slip"]) / 1e4
    c_out = (costs["taker"] + costs["slip"]) / 1e4
    den = abs(e - st) + e * (c_in + c_out)
    r_px = (side * (px - e) - c_in * e - c_out * px) / den
    assert len(idx) == 0 or abs(r_px[0] - net_r(side, e, st, float(px[0]), costs=costs)) < 1e-9
    f_at = funding_cum_r(fu, d["path"], tr, cm[idx], den) if len(idx) else np.zeros(0)
    own_f = None if own is None else float(funding_cum_r(fu, d["path"], tr, np.asarray([own]), den)[0])
    return {"idx": idx, "t": cm[idx], "r_px": r_px, "f": f_at, "R": None if tr.get("net_r") is None else float(tr["net_r"]),
            "F": own_f, "den": den}


def first_fire(trig: np.ndarray) -> int | None:
    k = np.flatnonzero(np.asarray(trig, bool))
    return int(k[0]) if len(k) else None


def exit_r(mk: dict, k: int | None, with_funding: bool = True) -> float | None:
    """Net R when exiting at candidate close k (None = own exit); funding paid included unless with_funding is False."""
    if k is None:
        if mk["R"] is None:
            return None
        return mk["R"] + (mk["F"] if with_funding else 0.0)
    return float(mk["r_px"][k] + (mk["f"][k] if with_funding else 0.0))


def tighten_r(tr: dict, d: dict, mk: dict, k: int | None, fu: dict | None, costs: dict, kk: float = TIGHT_K) -> tuple[float | None, bool]:
    """Arm: at trigger close k move the stop to close x exp(-side kk sigma_4h) if that is tighter; the 1h bars opening at or after
    that close (and ending at or before the own exit) are checked against the new stop (gap -> the open). (R with funding, hit)."""
    from ai_trader.agent.trend_sleeves import net_r

    base = exit_r(mk, None)
    if k is None:
        return base, False
    t = int(mk["idx"][k])
    side, e, st0 = int(tr["side"]), float(tr["entry"]), float(tr["stop"])
    c = float(np.asarray(d["close"], float)[t])
    sg = float(np.asarray(d["sigma"], float)[t])
    if not np.isfinite(sg) or sg <= 0:
        return base, False
    ns = c * np.exp(-side * kk * sg)
    if (side > 0 and ns <= st0) or (side < 0 and ns >= st0):
        return base, False
    p = d["path"]
    ts = np.asarray(p["ts"], np.int64)
    own = np.iinfo(np.int64).max if tr.get("exit_ms") is None else int(tr["exit_ms"])
    i0 = int(np.searchsorted(ts, int(mk["t"][k]), side="left"))
    i1 = int(np.searchsorted(ts + H1, own, side="right"))
    lo, hi, op = (np.asarray(p[x], float)[i0:i1] for x in ("l", "h", "o"))
    hit = np.flatnonzero(lo <= ns) if side > 0 else np.flatnonzero(hi >= ns)
    if len(hit) == 0:
        return base, False
    i = int(hit[0])
    gap = (side > 0 and op[i] < ns) or (side < 0 and op[i] > ns)
    x = float(op[i]) if gap else float(ns)
    tx = int(ts[i0 + i]) + H1
    f = float(funding_cum_r(fu, p, tr, np.asarray([tx]), mk["den"])[0])
    return float(net_r(side, e, st0, x, costs=costs)) + f, True


def core_reversal(tr: dict, d: dict, mk: dict, pct: np.ndarray) -> np.ndarray:
    """Arm: the card's core verdict (challenge.verdict_of on CORE_KEYS) is 'reversal warning' at each candidate close, with
    M_level / M_slope from spec A's s (a = side x s; slope = a - a six 4h closes earlier), M_stop from the stop distance in
    sigma_4h at the close, P_funding from pct; P_oi unavailable on history (missing inputs score 0, as the card)."""
    from ai_trader.desk import challenge as CH

    side = int(tr["side"])
    s = np.nan_to_num(np.asarray(d["s"], float))
    sig = np.asarray(d["sigma"], float)
    cl = np.asarray(d["close"], float)
    out = np.zeros(len(mk["idx"]), bool)
    for j, t in enumerate(mk["idx"]):
        a = side * s[t]
        f = {"side": side, "a": float(a), "slope": float(a - side * s[t - 6]) if t >= 6 else None,
             "stop_sig": CH._stop_sig(float(cl[t]), float(tr["stop"]), float(sig[t])) if np.isfinite(sig[t]) else None,
             "fund_pct": None if not np.isfinite(pct[j]) else float(pct[j])}
        out[j] = CH.verdict_of(CH.score_points(f), CH.CORE_KEYS)[1] == "reversal warning"
    return out


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/fcrowd" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/fcrowd/)")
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
        raise SystemExit("FCROWD: premise.json missing (run the premise D-FCROWD-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"FCROWD: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"FCROWD: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("FCROWD",)) -> dict:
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
    head = f"## {row['ts'][11:16]} UTC [{kind}] {title}".encode()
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
    root = Path(os.environ.get("FCROWD_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "fcrowd_ledger_root"))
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
