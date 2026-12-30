"""DESKNUM shared pieces (IDEATION-18 2026-12-30g programme 4 part 1, charter v4): constants, guarded writes, the RB-1
gate, the registered statistics and the captured appends to the shared files.

Ids: D-DESKNUM-P (premise outputs), D-XSREL-FIELD (exact check on the printed band field), AUD-XSREL-4H (desk audit: the
printed xs v3 relative 4h ACI 80 % band) and AUD-FPRED-SNAP (desk audit: the printed predicted funding rate).

Read-only inputs: the desk snapshots research/desk/<date>/<slot>/xs.json (one slot at a time), the xs v3 journal
data/journal/live_xs_v3/<date>.jsonl (the band's own line: present tokens, close_ref, raw quantiles), the lake's Bybit 1h
LAST bars (Lake.read_asof), data/research/allperp/funding/<sym>.parquet (settled rates) and, for RB-1, the frozen AUDIT3
code with its inputs (data/journal/live_xs_v4, data/research/xs_v4/raw). Derived data go to data/research/desknum/
(guarded, < 20 MB). Nothing is downloaded, deleted, started or stopped; research/desk, the lake, config/, crates/, the
desk code (src/ai_trader/desk), the live xs loop and pinned / frozen functions are read or imported only.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, norm_sf, sidak  # noqa: F401  (frozen helpers)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "desknum"
CAP = OUT / "append"
DESK = ROOT / "research" / "desk"
V3_JOURNAL = ROOT / "data" / "journal" / "live_xs_v3"
FUND = ROOT / "data" / "research" / "allperp" / "funding"
VERSION = "desknum.v1"
PROGRAMME = "DESKNUM"
SEED = 20261831
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def ms_of(s) -> int | None:
    if s is None:
        return None
    return int(datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp() * 1000)


def iso(t) -> str | None:
    return None if t is None else datetime.fromtimestamp(int(t) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------------------- segments
SNAP_LO = ms(2026, 11, 15)
SNAP_CUT = ms(2026, 12, 30)           # slots with as_of >= this are never used (fixed before registration)
# The ideation's parts (11-15 .. 12-07 / 12-08 .. 12-30). The premise found 3 snapshot days in the ideation's Part A, so the
# registered parts are the two halves of the 22 snapshot days before SNAP_CUT (amended before registration, from counts).
IDEATION_PARTS = {"A": (ms(2026, 11, 15), ms(2026, 12, 8)), "B": (ms(2026, 12, 8), SNAP_CUT)}
PARTS = {"A": (SNAP_LO, ms(2026, 12, 19)), "B": (ms(2026, 12, 19), SNAP_CUT)}
STALE_MIN = 120.0                      # DESKFIX-8 / AUDIT3 stale-line threshold
MIN_BASKET = 5                         # xs_v3.relative_realised's min_n
MIN_DAYS = 8                           # a part with fewer snapshot days is inconclusive

# AUD-XSREL-4H (registered)
NOMINAL = 0.20
BAND = (0.15, 0.25)
# AUD-FPRED-SNAP (registered)
R_TARGET = 0.8
R_H0 = 1.0
MIN_SYMS = 10
FUND_END = ms(2026, 12, 30)            # allperp funding holds settlements through 2026-12-30 00:00 (its 02:40 refresh)
PRE = (ms(2026, 10, 1), ms(2026, 11, 14))   # pre-snapshot settlements (tie structure, null design)

N_BOOT = 2000
N_BOOT_SIM = 400
ALPHA2 = 0.05                          # 90 % two-sided percentile interval: 5 / 95 %

IDS = ("D-DESKNUM-P", "D-XSREL-FIELD", "AUD-XSREL-4H", "AUD-FPRED-SNAP")
PRIOR = {"AUD-XSREL-4H": 0.267, "AUD-FPRED-SNAP": 0.300}


def part_of(t_ms: int, parts: dict = PARTS) -> str | None:
    for p, (a, b) in parts.items():
        if a <= t_ms < b:
            return p
    return None


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/desknum/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/desknum/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("DESKNUM: premise.json missing (run the premise D-DESKNUM-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"DESKNUM: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


# ============================================================================ statistics (registered)
def day_totals(day, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    day, y = np.asarray(day), np.asarray(y, float)
    u, inv = np.unique(day, return_inverse=True)
    s = np.bincount(inv, weights=y, minlength=len(u))
    n = np.bincount(inv, minlength=len(u)).astype(float)
    return u, s, n


def boot_share(s: np.ndarray, n: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Day-cluster bootstrap of a share (ratio of sums): days resampled with replacement."""
    rng = np.random.default_rng(seed)
    k = len(s)
    idx = rng.integers(k, size=(n_boot, k))
    return s[idx].sum(1) / n[idx].sum(1)


def share_interval(y, day, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Miss share m = mean(y) with the day-cluster percentile 90 % interval (5 / 95 %), the CR1 day-cluster SE and the
    design effect against the binomial SE."""
    y, day = np.asarray(y, float), np.asarray(day)
    ok = np.isfinite(y)
    y, day = y[ok], day[ok]
    if len(y) == 0:
        return {"n": 0, "days": 0, "m": None, "lb90": None, "ub90": None}
    _, s, n = day_totals(day, y)
    m = float(y.mean())
    bs = boot_share(s, n, n_boot, seed)
    G = len(s)
    r = s - m * n
    se = math.sqrt(G / (G - 1) * float((r ** 2).sum())) / float(n.sum()) if G > 1 else float("nan")
    se_bin = math.sqrt(m * (1 - m) / len(y)) if 0 < m < 1 else float("nan")
    return {"n": int(len(y)), "days": int(G), "m": m, "lb90": float(np.quantile(bs, ALPHA2)), "ub90": float(np.quantile(bs, 1 - ALPHA2)),
            "se_cluster": se, "deff": (se / se_bin) ** 2 if se_bin and se_bin > 0 and math.isfinite(se) else None}


def band_part_rule(r: dict) -> tuple[bool, bool]:
    """AUD-XSREL-4H part: passes iff the day-cluster 90 % interval lies inside [0.15, 0.25] (with >= MIN_DAYS days);
    fails iff it lies wholly above 0.25 or wholly below 0.15."""
    if r.get("m") is None or r.get("days", 0) < MIN_DAYS:
        return False, False
    ps = BAND[0] <= r["lb90"] and r["ub90"] <= BAND[1]
    fl = r["lb90"] > BAND[1] or r["ub90"] < BAND[0]
    return bool(ps), bool(fl)


def two_part_verdict(pa: tuple[bool, bool], pb: tuple[bool, bool]) -> str:
    """Supports iff both parts pass; contradicts iff either part fails; inconclusive otherwise."""
    if pa[0] and pb[0]:
        return "supports"
    if pa[1] or pb[1]:
        return "contradicts"
    return "inconclusive"


def med_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """median(a) / median(b) with 0 / 0 := 1 and x / 0 := inf."""
    ma, mb = float(np.median(a)), float(np.median(b))
    if mb == 0:
        return 1.0 if ma == 0 else math.inf
    return ma / mb


def fund_interval(e_pred, e_last, sym, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """AUD-FPRED-SNAP statistic on informative rows (triple ties pred == last == next removed upstream):
    R = median |pred - next| / median |last - next|; symbol-cluster percentile 90 % interval (5 / 95 %); companions: the
    MAE ratio and the win share P(e_pred < e_last | e_pred != e_last) with the same bootstrap draws."""
    e_pred, e_last, sym = np.asarray(e_pred, float), np.asarray(e_last, float), np.asarray(sym)
    if len(e_pred) == 0:
        return {"n": 0, "symbols": 0, "R": None, "lb90": None, "ub90": None}
    u, inv = np.unique(sym, return_inverse=True)
    groups = [np.where(inv == g)[0] for g in range(len(u))]
    rng = np.random.default_rng(seed)
    R = med_ratio(e_pred, e_last)
    neq = e_pred != e_last
    win = float((e_pred[neq] < e_last[neq]).mean()) if neq.any() else None
    mae = float(e_pred.mean() / e_last.mean()) if e_last.mean() > 0 else math.inf
    bs, bw, bm = [], [], []
    for _ in range(n_boot):
        ix = np.concatenate([groups[g] for g in rng.integers(len(u), size=len(u))])
        a, b = e_pred[ix], e_last[ix]
        bs.append(med_ratio(a, b))
        q = a != b
        bw.append(float((a[q] < b[q]).mean()) if q.any() else np.nan)
        bm.append(float(a.mean() / b.mean()) if b.mean() > 0 else math.inf)
    bs, bw, bm = np.array(bs), np.array(bw), np.array(bm)
    fw = np.isfinite(bw)
    qq = lambda x, a: float(np.quantile(x, a, method="inverted_cdf"))  # noqa: E731  (no interpolation: draws may be inf)
    return {"n": int(len(e_pred)), "symbols": int(len(u)), "R": R, "lb90": qq(bs, ALPHA2), "ub90": qq(bs, 1 - ALPHA2),
            "median_e_pred_bp": float(np.median(e_pred)) * 1e4, "median_e_last_bp": float(np.median(e_last)) * 1e4,
            "mae_ratio": mae, "mae_lb90": qq(bm, ALPHA2), "mae_ub90": qq(bm, 1 - ALPHA2),
            "win_share": win, "win_lb90": float(np.quantile(bw[fw], ALPHA2)) if fw.any() else None,
            "win_ub90": float(np.quantile(bw[fw], 1 - ALPHA2)) if fw.any() else None,
            "share_e_last_zero": float((e_last == 0).mean()), "share_e_pred_zero": float((e_pred == 0).mean()),
            "p_ge1": (1 + int(np.sum(bs >= R_H0))) / (len(bs) + 1)}


def fund_part_rule(r: dict) -> tuple[bool, bool]:
    """AUD-FPRED-SNAP part: passes iff R <= 0.8 and ub90 < 1.0 (with >= MIN_SYMS symbols); fails iff lb90 > 1.0."""
    if r.get("R") is None or r.get("symbols", 0) < MIN_SYMS:
        return False, False
    return bool(r["R"] <= R_TARGET and r["ub90"] < R_H0), bool(r["lb90"] > R_H0)


# ============================================================================ captured appends
def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def origin_registry(rev: str = "origin/main") -> dict:
    from ai_trader.research.relgap.common import origin_registry as _o

    return _o(rev)


def diary(kind: str, title: str, body: str, hyps=(), tags=("DESKNUM",)) -> dict:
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
    m.setdefault("tier3a_eligible", False)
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
