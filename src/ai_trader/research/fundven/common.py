"""FUNDVEN shared pieces (IDEATION-16 2026-12-30e programme 5, charter v4): constants, guarded writes, the trailing empirical
funding table (venue x interval x side), its segment statistic and verdict rules, and the captured appends.

Ids: D-FUNDVEN-0 (premise outputs), OSA-FUNDTAB-ROLL (programme primary), later reads OSA-FUNDTAB-ROLL-L, OSA-FPHI-8H-L,
OSA-FPHI-7D-L, OSA-FPHI-BN-L (the last three post hoc), exact checks D-FUNDVEN-ARITH and D-BNFUND-FEED.

Measurement only. Inputs are read-only: FUNDTOT's panels (fundtot.data: FUNDDECAY's Bybit allperp eligible extremes, REPL-2b's
Binance origins, FUNDDECAY's Deribit rows), FUNDTOT's res_total.json (reproduction), V1CCOST's er_fund (arithmetic), the raw
Binance funding archive data/research/relx/binance_funding (+ binance_funding_rest) and, for the later reads only, the allperp
files or the lake (Lake.read_asof). Derived data go to data/research/fundven/ (guarded). Nothing is downloaded or deleted.
config/, crates/, the lake, desk code (desk/xs.py imported, never edited), desk loops, the engine and the frozen comparator code
(fundtot, funddecay, readaud, repl2b) are imported at most. The funding cost line is a desk decision; nothing is applied.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "fundven"
CAP = OUT / "append"
VERSION = "fundven.v1"
PROGRAMME = "FUNDVEN"
SEED = 20261700
N_BOOT = 2000
H1 = 3_600_000
DAY = 86_400_000


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def month_start(y: int, m: int) -> int:
    return ms(y + (m - 1) // 12, (m - 1) % 12 + 1, 1)


def months(y0: int, m0: int, y1: int, m1: int) -> list[tuple[int, int]]:
    """[start, end) of each calendar month from (y0, m0) to (y1, m1) inclusive."""
    out = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append((month_start(y, m), month_start(y, m + 1)))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


# ---- segments (fixed before any statistic); origins are 00:00 UTC settlements in the test month
CUT = ms(2026, 7, 1)
SEG = {"BN1": ("bn", months(2021, 7, 2022, 12)),      # llm_in_sample: Binance 2021-07 .. 2022-12 (18 months)
       "BN2": ("bn", months(2023, 1, 2026, 6)),       # llm_in_sample: Binance 2023-01 .. 2026-06 (42 months; origins <= 06-24)
       "BY1": ("by", months(2025, 6, 2026, 6)),       # llm_in_sample: Bybit 2025-06 .. 2026-06 (13 months; the first with a 90-day table)
       "BNHO": ("bn", months(2026, 7, 2026, 11)),     # clean_holdout: Binance 2026-07 .. 11 (origins <= 11-23)
       "BYHO": ("by", months(2026, 7, 2026, 11))}     # clean_holdout: Bybit 2026-07 .. 11
IS_SEGS = ("BN1", "BN2", "BY1")
HO_SEGS = ("BNHO", "BYHO")
WINDOW_D = 90
MIN_CELL = 30
PHI_DESK, PHI_MED, PHI_T = 0.85, 0.40, 0.58
LO, HI = math.log(0.8), math.log(1.25)

# ---- later reads (origins 2027-01-04 .. 06-23; t + 7 d <= 2027-06-30); read on or after 2027-07-01
L_ORIGINS = (ms(2027, 1, 4), ms(2027, 6, 23))
L_TABLE_FROM = ms(2026, 10, 1)                     # panel origins from here so January's 90-day table exists
L_READ = ms(2027, 7, 1)
L_AS_OF = datetime(2027, 7, 1, 0, 0, tzinfo=UTC)
L_MONTHS = [(L_ORIGINS[0], month_start(2027, 2))] + months(2027, 2, 2027, 6)   # test months; January from the first registered origin
PHI_8H, PHI_7D, PHI_BN = 0.66, 0.81, 0.75          # FUNDTOT's post-result descriptions (8 h cell, 7-day total fit, Binance 'about 0.75')
MIN_ROWS_L, MIN_DAYS_L = 300, 60
MIN_ROWS_L8 = 150
BN_REACH = 0.8                                      # Binance later read: >= 80 % of symbols with prints in 2026-11 reach 2027-06-30

FAMILY = {"D-FUNDVEN-0": "data_quality", "OSA-FUNDTAB-ROLL": "DESKAUD", "OSA-FUNDTAB-ROLL-L": "DESKAUD", "OSA-FPHI-8H-L": "DESKAUD",
          "OSA-FPHI-7D-L": "DESKAUD", "OSA-FPHI-BN-L": "DESKAUD", "D-FUNDVEN-ARITH": "DESKAUD", "D-BNFUND-FEED": "DESKAUD"}
PRIMARY = "OSA-FUNDTAB-ROLL"


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/fundven" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/fundven/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate() -> dict:
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("FUNDVEN: premise.json missing (run the premise step D-FUNDVEN-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"FUNDVEN: premise checks did not pass (RB-1): {bad}")
    return pr


# ============================================================================ the table (unit-tested)
def table_rows(t, sym, side, iv, num, cost, mlist, window_d: int = WINDOW_D, lag_ms: int = DAY, min_cell: int = MIN_CELL) -> dict:
    """The trailing empirical table applied month by month on one venue's rows.

    For each test month [m0, m1): training rows = the venue's rows with t in [m0 - window_d days, m0 - lag_ms] (realised known by m0:
    lag 24 h for the 24 h horizon, 7 d for the 7-day horizon). Cell (interval, side = sign of the last print): ratio = sum num /
    sum cost over its training rows when it has >= min_cell rows and both sums are > 0; else the venue x side cell; else the
    venue's pooled ratio; else no forecast (the month's rows are dropped and counted). Test rows: t in [m0, m1). Returns, for the
    scored rows, num, the table cost (ratio x cost), the month index, the symbol, the level used and the ratio, plus counts."""
    t = np.asarray(t, np.int64)
    side = np.sign(np.asarray(side, float)).astype(int)
    iv = np.asarray(iv, float)
    num = np.asarray(num, float)
    cost = np.asarray(cost, float)
    sym = np.asarray(sym)
    keep_num, keep_den, keep_m, keep_s, keep_lvl, keep_r = [], [], [], [], [], []
    counts = {"months": 0, "scored_months": 0, "rows": 0, "dropped_no_table": 0, "level": {"cell": 0, "side": 0, "venue": 0}}
    for k, (m0, m1) in enumerate(mlist):
        tr = (t >= m0 - window_d * DAY) & (t <= m0 - lag_ms)
        te = (t >= m0) & (t < m1)
        counts["months"] += 1
        if not te.any():
            continue

        def rat(mask):
            if mask.sum() < min_cell:
                return None
            a, b = float(num[mask].sum()), float(cost[mask].sum())
            return a / b if a > 0 and b > 0 else None

        pooled = rat(tr)
        side_r = {s: rat(tr & (side == s)) for s in (-1, 1)}
        cell_r = {}
        for c in np.unique(iv[te]):
            for s in (-1, 1):
                cell_r[(c, s)] = rat(tr & (iv == c) & (side == s))
        idx = np.flatnonzero(te)
        r = np.full(len(idx), np.nan)
        lvl = np.full(len(idx), "", dtype=object)
        for j, i in enumerate(idx):
            v = cell_r.get((iv[i], side[i]))
            if v is not None:
                r[j], lvl[j] = v, "cell"
            elif side_r.get(side[i]) is not None:
                r[j], lvl[j] = side_r[side[i]], "side"
            elif pooled is not None:
                r[j], lvl[j] = pooled, "venue"
        ok = np.isfinite(r)
        counts["dropped_no_table"] += int((~ok).sum())
        if ok.any():
            counts["scored_months"] += 1
        counts["rows"] += int(ok.sum())
        for q in ("cell", "side", "venue"):
            counts["level"][q] += int((lvl[ok] == q).sum())
        keep_num.append(num[idx][ok])
        keep_den.append(r[ok] * cost[idx][ok])
        keep_m.append(np.full(int(ok.sum()), k))
        keep_s.append(sym[idx][ok])
        keep_lvl.append(lvl[ok])
        keep_r.append(r[ok])
    cat = (lambda xs, dt=float: np.concatenate(xs) if xs else np.array([], dtype=dt))
    return {"num": cat(keep_num), "den": cat(keep_den), "month": cat(keep_m, np.int64), "symbol": cat(keep_s, object), "level": cat(keep_lvl, object),
            "ratio": cat(keep_r), "counts": counts}


def seg_test(tab: dict, seed: int, B: int = N_BOOT) -> dict:
    """OSA-FUNDTAB-ROLL per segment (registered): L = ln(sum realised payer funding / sum table cost); month-cluster (seed) and
    symbol-cluster (seed + 1) bootstraps of L (fundtot.common.band_test, B draws); rule fundtot.common.total_part with no grid edge:
    pass iff L is inside (ln 0.8, ln 1.25) and max(p_band month, p_band symbol) < 0.05 (both 90 % intervals inside the band);
    contradicts iff both 90 % intervals lie wholly outside the band on the same side; fewer than 30 rows: neither."""
    from ai_trader.research.fundtot import common as FC

    mo = FC.band_test(tab["num"], tab["den"], tab["month"], B=B, seed=seed)
    sy = FC.band_test(tab["num"], tab["den"], tab["symbol"], B=B, seed=seed + 1)
    part = FC.total_part(mo, sy, False)
    return {"month": mo, "symbol": sy, "part": part, "rows": int(len(tab["num"])), "months": int(len(np.unique(tab["month"]))) if len(tab["month"]) else 0,
            "symbols": int(len(np.unique(tab["symbol"]))) if len(tab["symbol"]) else 0, "counts": tab["counts"]}


def std_verdict(is_pass: bool, is_contra: bool, ho_pass: bool, ho_contra: bool) -> tuple[str, str, str]:
    vi = "supports" if is_pass else ("contradicts" if is_contra else "inconclusive")
    vh = "supports" if (is_pass and ho_pass) else ("contradicts" if ho_contra else "inconclusive")
    ov = "supports" if (vi == "supports" and vh == "supports") else ("contradicts" if "contradicts" in (vi, vh) else "inconclusive")
    return vi, vh, ov


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None and np.isfinite(v))
    m, o, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        o[k] = run
    return {k: o.get(k) for k in p}


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("FUNDVEN",)) -> dict:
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


def record(hid: str, segment_: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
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
        row = H.record(hid, segment_, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
