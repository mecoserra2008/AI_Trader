"""DBTFUND shared pieces (IDEATION-13 2026-12-30b programme 3, charter v3): constants, guarded writes, the registered
segment / verdict rules, the week-cluster bootstrap and the captured appends to the shared files.

Ids: D-DBTFUND-0 (premise outputs), REP-FCAP-DBT (programme primary, replication of H-FCAP-2), REP-FREAD-DBT (replication of
H-AUD-FREAD) and the IP-1 later reads REP-FCAP-DBT-L and REP-FREAD-DBT-L.

Measurement only. Inputs are read-only: the lake (Lake.read_asof: alt_series source=deribit perp_funding_1h / _8h, Deribit
1h bars, Bybit funding for the pilot), FCAP's / REPL's / REPL-2b's / READAUD's stored outputs (reproductions), altwk raw
funding and casclong by1h (the H-FCAP-2 feature rebuild). Derived data go to data/research/dbtfund/ (guarded). Nothing is
downloaded or deleted. config/, crates/, the lake, the archive, desk loops, the engine and the frozen comparator code
(fcap.fcap2, fundr.data, readaud.fread, repl.fcapbn, repl2b.freadbn) are imported at most, never edited. Never reads
data/research/options* or deribit_ticks.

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
OUT = ROOT / "data" / "research" / "dbtfund"
CAP = OUT / "append"
VERSION = "dbtfund.v1"
PROGRAMME = "DBTFUND"
SEED = 20261243
N_BOOT = 2000
MIN = 60_000
H1 = 3_600_000
H8 = 8 * H1
DAY = 86_400_000
WEEK = 7 * DAY
ENTS = ("BTC", "ETH")


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


# ---- data cut (fixed before any statistic)
AS_OF = datetime(2026, 12, 30, 0, 0, tzinfo=UTC)   # lake reads: rows with known_ts < AS_OF
T_END = ms(2026, 12, 29, 16)                        # last 8h value used anywhere (sum of the 1h prints 08:00 .. 15:00)
CUT = ms(2026, 7, 1)                                # research.knowledge_cutoff: llm_in_sample < CUT <= clean_holdout

# ---- REP-FCAP-DBT (frozen FCAP-2 walk; quarterly expanding refits)
REFITS = [ms(y, m, 1) for y in range(2020, 2027) for m in (1, 4, 7, 10) if ms(y, m, 1) <= ms(2026, 10, 1)]
FCAP_IS = (ms(2020, 1, 1), ms(2026, 6, 28))         # targets end <= 2026-07-01 00:00
FCAP_HO = (CUT, ms(2026, 12, 26, 16))               # targets end <= T_END
DM_LAG = 9                                          # H-FCAP-2 / H-REP-FCAP-BN: HLN-DM lag 9 on origin means

# ---- REP-FREAD-DBT (frozen READAUD functions)
FREAD_HO_LAST = ms(2026, 12, 22)                    # last 00:00 origin with t + 7 d <= T_END

# ---- later reads (IP-1)
FCAP_L = (ms(2027, 1, 4), ms(2027, 6, 30, 16))      # origins; targets end <= FCAP_L_TEND
FCAP_L_TEND = ms(2027, 7, 3, 16)
FCAP_L_REFITS = REFITS + [ms(2027, 1, 1), ms(2027, 4, 1)]
FREAD_L = (ms(2027, 1, 4), ms(2027, 6, 30))         # 00:00 origins; t + 7 d <= FREAD_L_TEND
FREAD_L_TEND = ms(2027, 7, 7)
LATER_READ = ms(2027, 7, 8)
LATER_AS_OF = datetime(2027, 7, 8, 0, 0, tzinfo=UTC)

FAMILY = {"D-DBTFUND-0": "data_quality", "REP-FCAP-DBT": "FCAP", "REP-FREAD-DBT": "DESKAUD", "REP-FCAP-DBT-L": "FCAP",
          "REP-FREAD-DBT-L": "DESKAUD"}
PRIMARY = "REP-FCAP-DBT"
SECONDARIES = ("REP-FREAD-DBT",)
THR_FREAD = math.log(0.8)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/dbtfund" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/dbtfund/)")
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


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("DBTFUND: premise.json missing (run the premise step D-DBTFUND-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"DBTFUND: premise checks did not pass (RB-1): {bad}")
    return pr


# ============================================================================ Deribit 8h values (unit-tested)
def build_f8(t1: np.ndarray, v1: np.ndarray, t_end: int | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """8h values on the 00 / 08 / 16 UTC grid from Deribit's hourly interest prints.

    A 1h print with event_ts e covers [e, e + 1 h) and is known at e + 1 h (+ seconds). F8(T) = the sum of the eight prints
    with event_ts T - 8 h .. T - 1 h, i.e. the interest accrued over [T - 8 h, T), known at T. A grid point with a missing or
    non-finite print in its window is dropped (never filled). Only T <= t_end are returned."""
    t1 = np.asarray(t1, np.int64)
    v1 = np.asarray(v1, float)
    cnt = {"prints": int(len(t1)), "dropped_grid": 0}
    if not len(t1):
        return np.array([], np.int64), np.array([], float), cnt
    m = dict(zip(t1.tolist(), v1.tolist(), strict=True))
    first = -(-(int(t1.min()) + H8) // H8) * H8
    last = (int(t1.max()) + H1) // H8 * H8
    if t_end is not None:
        last = min(last, t_end // H8 * H8)
    T, F = [], []
    for g in range(first, last + 1, H8):
        vals = [m.get(g - k * H1) for k in range(1, 9)]
        if any(v is None or not math.isfinite(v) for v in vals):
            cnt["dropped_grid"] += 1
            continue
        T.append(g)
        F.append(float(sum(vals)))
    cnt["grid_points"] = len(T)
    return np.array(T, np.int64), np.array(F, float), cnt


def rolling8_from_1h(t1: np.ndarray, v1: np.ndarray, at: np.ndarray, offsets=range(0, 8)) -> np.ndarray:
    """Sum of the 1h prints with event_ts at - k h for k in offsets (NaN if any is missing): the alignment check against
    the lake's perp_funding_8h (D-DBT-FUND-QA's best alignment (T - 8 h, T] = offsets 0 .. 7)."""
    m = dict(zip(np.asarray(t1, np.int64).tolist(), np.asarray(v1, float).tolist(), strict=True))
    out = np.full(len(at), np.nan)
    for i, T in enumerate(np.asarray(at, np.int64).tolist()):
        vals = [m.get(T - k * H1) for k in offsets]
        if all(v is not None for v in vals):
            out[i] = sum(vals)
    return out


# ============================================================================ segments and verdict rules (unit-tested)
def fcap_segment(t: np.ndarray, is_win=FCAP_IS, ho_win=FCAP_HO) -> np.ndarray:
    t = np.asarray(t, np.int64)
    return np.where((t >= is_win[0]) & (t <= is_win[1]), "IS", np.where((t >= ho_win[0]) & (t <= ho_win[1]), "HO", ""))


def fread_segment(t: np.ndarray, ho_last: int = FREAD_HO_LAST) -> np.ndarray:
    """IS: origins with t + 7 d <= CUT; HO: CUT <= t <= ho_last (readaud.fread.segment_of with Deribit's last origin)."""
    t = np.asarray(t, np.int64)
    s = np.full(len(t), "", dtype=object)
    s[t + WEEK <= CUT] = "IS"
    s[(t >= CUT) & (t <= ho_last)] = "HO"
    return s


def iso_week(t_ms: np.ndarray) -> np.ndarray:
    """Monday-anchored UTC week index (READAUD's iso_week)."""
    return ((np.asarray(t_ms, np.int64) - 345_600_000) // WEEK).astype(np.int64)


def week_boot(d: np.ndarray, t: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Mean of per-origin d with an ISO-week cluster bootstrap (resample weeks with replacement; statistic = sum d / origins
    over the drawn weeks). p_gt = (1 + #{m* - m >= m}) / (B + 1) (H1 mean > 0, centred); p_lt the mirror; lb95 / ub95 =
    the 5 / 95 % quantiles of m*."""
    d, t = np.asarray(d, float), np.asarray(t, np.int64)
    k = np.isfinite(d)
    d, t = d[k], t[k]
    if len(d) < 5:
        return {"n": int(len(d)), "mean": float(d.mean()) if len(d) else None, "p_gt": None, "p_lt": None, "lb95": None, "ub95": None, "weeks": 0}
    g = iso_week(t)
    ug, inv = np.unique(g, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(ug))
    c = np.bincount(inv, minlength=len(ug)).astype(float)
    m = float(d.mean())
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))
        bs[b] = float(w @ s) / float(w @ c)
    return {"n": int(len(d)), "weeks": int(len(ug)), "mean": m, "se": float(bs.std(ddof=1)),
            "p_gt": (1 + int(np.sum(bs - m >= m))) / (n_boot + 1), "p_lt": (1 + int(np.sum(bs - m <= m))) / (n_boot + 1),
            "lb95": float(np.quantile(bs, 0.05)), "ub95": float(np.quantile(bs, 0.95))}


def fcap_part(dm: dict, boot: dict) -> dict:
    """REP-FCAP-DBT per segment: pass iff mean d > 0 and decisive p = max(week-bootstrap p_gt, HLN-DM p_gt) < 0.05;
    contradicts iff the bootstrap ub95 < 0."""
    pg = [p for p in (boot.get("p_gt"), dm.get("p_gt")) if p is not None]
    dec = max(pg) if len(pg) == 2 else None
    m = boot.get("mean")
    ok = m is not None and dec is not None
    return {"mean": m, "decisive_p": dec, "p_boot": boot.get("p_gt"), "p_dm": dm.get("p_gt"), "ub95": boot.get("ub95"),
            "pass": bool(ok and m > 0 and dec < 0.05), "contra": bool(boot.get("ub95") is not None and boot["ub95"] < 0)}


def fread_part(tm: dict, thr: float = THR_FREAD) -> dict:
    """REP-FREAD-DBT per segment (repl2b.freadbn's rule with IDEATION-13's contradiction bound): pass iff median ln ratio
    < ln 0.8 and the week-cluster bootstrap p_reg < 0.05; contradicts iff lb95 (the lower 5 % order statistic of the
    bootstrap medians) > ln 0.8. Fewer than 30 eligible origins: neither."""
    med, p = tm.get("median"), tm.get("p_reg")
    lb = tm.get("lb95")
    ok = tm.get("n", 0) >= 30 and med is not None and p is not None
    return {"n": tm.get("n"), "median": med, "ratio_median": math.exp(med) if (med is not None and np.isfinite(med)) else (0.0 if med is not None else None),
            "p_reg": p, "p_opp": tm.get("p_opp"), "lb95": lb, "pass": bool(ok and med < thr and p < 0.05),
            "contra": bool(ok and lb is not None and np.isfinite(lb) and lb > thr)}


def std_verdict(is_pass: bool, is_contra: bool, ho_pass: bool, ho_contra: bool) -> tuple[str, str, str]:
    """REPL's STD rule: IS supports iff it passes, contradicts iff its fail condition holds; HO supports iff IS supports and
    HO passes, contradicts iff HO's fail condition holds; overall supports iff both support, contradicts iff either
    contradicts, else inconclusive."""
    vi = "supports" if is_pass else ("contradicts" if is_contra else "inconclusive")
    vh = "supports" if (is_pass and ho_pass) else ("contradicts" if ho_contra else "inconclusive")
    ov = "supports" if (vi == "supports" and vh == "supports") else ("contradicts" if "contradicts" in (vi, vh) else "inconclusive")
    return vi, vh, ov


def one_read_verdict(part: dict, enough: bool) -> str:
    """Later reads: one clean_holdout row; supports iff the part passes, contradicts iff its fail condition holds."""
    if not enough:
        return "inconclusive"
    return "supports" if part["pass"] else ("contradicts" if part["contra"] else "inconclusive")


def holm(p: dict) -> dict:
    from ai_trader.research.v1ccost.common import holm as _h

    return _h(p)


def sidak(p, n: int):
    from ai_trader.research.v1ccost.common import sidak as _s

    return _s(p, n)


def power_one_sided(delta: float, se: float, z: float = 1.6449) -> float:
    """P(estimate - z se > 0) for an estimate ~ N(delta, se)."""
    from scipy.stats import norm

    if se is None or not se > 0:
        return float("nan")
    return float(norm.sf(z - delta / se))


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("DBTFUND",)) -> dict:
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
