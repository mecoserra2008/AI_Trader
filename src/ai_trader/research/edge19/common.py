"""EDGE19 shared pieces (IDEATION-19 2026-12-30h, commit 08671d6, programme 9 EDGE19; charter v4): constants, the pure venue-switch
and stop-width helpers (unit-tested in tests/test_edge19.py), guarded writes, the RB-1 gate and the captured appends.

Ids: D-VENUE-P (premise, descriptive; carries the stop-width premise too), OVL-VENUE-SWITCH (overlay, prior 0.03), OVL-STOP44-WS16
(overlay with a post hoc level, prior 0.03) and, where the premise's holdout power is below 0.5, their IP-1 later reads.

Edges priced as edges. OVL-VENUE-SWITCH is a COST claim (hold one constant long BTC exposure on the CME front month instead of the
Bybit perp in months when trailing perp funding is rich against the CME basis); nothing is long one venue and short the other.
OVL-STOP44-WS16 compares WS16 spec A with STOP_K 4.4 against 4.0 at fixed risk per trade; 4.4 was chosen after STOPBN's 6-sigma
truth (4.06-4.53) was seen, so it is a post hoc level and its prior stays at the 0.03 cap.

Inputs are read-only: data/research/cotx/raw/BTC_F.parquet and the lake's Bybit BTCUSDT 1h bars / funding through FUTCARRY's frozen
readers (futcarry.data); data/research/casclong/bn1h through STOPBN's frozen stream (stopbn.data.bn_stream); stored parent outputs
data/research/futcarry/res_carry.json and data/research/stopbn/res.json for RB-1. Frozen / pinned code (futcarry, stopbn, gateaud,
agent.trend_sleeves, killmon) is imported, never edited. Derived data go to data/research/edge19/ (guarded, < 20 MB). Nothing is
downloaded or deleted; no lake write; config/, crates/, desk loops, the engine, gates and the live stop cap are read at most.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import subprocess
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "edge19"
CAP = OUT / "append"
VERSION = "edge19.v1"
PROGRAMME = "EDGE19"
SEED = 20261990
DAY = 86_400_000
H1 = 3_600_000
CUT = "2026-07-01"

# ---------------------------------------------------------------------------------------------- OVL-VENUE-SWITCH
V_ERAS = {"E1": ("2020-04-01", "2023-01-01"), "E2": ("2023-01-01", "2025-07-01")}   # FUTCARRY's eras (spec: 2020-22, 2023-25H1)
V_GAP = ("2025-07-01", CUT)
V_HO = (CUT, "2026-12-23")                      # cotx/raw BTC_F ends 2026-12-22
V_SEGS = ("E1", "E2", "GAP", "HO")
TRAIL_D = 30                                    # trailing perp funding window (days, known at the decision)
SWITCH_THR = 0.10                               # CME when trailing funding (ann.) - CME basis (ann.) > 10 %/yr
PERP_LEG_BP = 5.5 + 2.0                         # config/risk.yaml costs: taker 5.5 bp + slippage 2.0 bp per market leg
CME_LEG_BP = 3.0                                # CME leg all-in (exchange + clearing + broker + half spread), conservative, fixed here
CME_LEG_BP_ARM = 6.0                            # arm: doubled CME leg
V_EFFECT = 0.03                                 # pre-stated effect for IP-1 power: +3 %/yr net (mid of the 2-4 %/yr break-even)
V_NBOOT = 10_000
V_NSIM = 2_000
V_LATER = ("2027-01-01", "2028-01-01")
V_LATER_READ = "2028-01-10"

# ---------------------------------------------------------------------------------------------- OVL-STOP44-WS16
S_K0, S_K1 = 4.0, 4.4
S_SEGS = ("E1", "E2", "E3", "HO")               # STOPBN's eras on bn4h (stopbn.common.ERAS)
S_IS = ("E1", "E2", "E3")
S_EFFECT = 0.02                                 # pre-stated effect for IP-1 power: +0.02 R per trade (a fifth of PRIOR_NET_R 0.10)
S_NBOOT = 2_000
S_NSIM = 1_000
BLOCK_CANDIDATES = (1, 10)                      # calendar-day block lengths examined by PS-1(d); the registered one is fixed there
S_LATER = ("2027-01-04", "2027-06-28")
S_LATER_READ = "2027-07-13"

FAMILY = {"D-VENUE-P": "DESKAUD", "OVL-VENUE-SWITCH": "carry", "OVL-STOP44-WS16": "TRISK",
          "OVL-VENUE-SWITCH-L": "carry", "OVL-STOP44-WS16-L": "TRISK"}
LEDGER = {"DESKAUD": "FORECAST", "carry": "CARRY", "TRISK": "TREND_OVERLAY"}
PRIOR = {"OVL-VENUE-SWITCH": 0.03, "OVL-STOP44-WS16": 0.03, "OVL-VENUE-SWITCH-L": 0.03, "OVL-STOP44-WS16-L": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ venue switch (pure, unit-tested)
def month_of(ds: str) -> str:
    return ds[:7]


def trailing_funding_ann(ft: np.ndarray, fr: np.ndarray, t: np.ndarray, days: int = TRAIL_D) -> tuple[np.ndarray, np.ndarray]:
    """Annualised sum of funding settlements with t - days < ts <= t (known at t), and the count of settlements."""
    cs = np.concatenate([[0.0], np.cumsum(fr)])
    i1 = np.searchsorted(ft, t, side="right")
    i0 = np.searchsorted(ft, t - days * DAY, side="right")
    return (cs[i1] - cs[i0]) * 365.0 / days, (i1 - i0).astype(np.int64)


def decisions(ds: np.ndarray, t: np.ndarray, x: np.ndarray, tau: np.ndarray, valid: np.ndarray, ft: np.ndarray, fr: np.ndarray,
              thr: float = SWITCH_THR, min_settle: int = 80) -> dict:
    """Monthly decisions: the first valid panel row of each calendar month. spread = trailing 30-day funding (ann.) - CME basis
    x * 365 / tau (ann.); state 1 (CME) iff spread > thr and the funding window holds >= min_settle settlements (8-hourly: 90),
    else 0 (perp)."""
    rows, seen = [], set()
    for i in range(len(ds)):
        if not valid[i] or tau[i] <= 0:
            continue
        m = month_of(str(ds[i]))
        if m in seen:
            continue
        seen.add(m)
        rows.append(i)
    idx = np.asarray(rows, dtype=np.int64)
    fa, nf = trailing_funding_ann(ft, fr, t[idx])
    basis = x[idx] * 365.0 / tau[idx]
    spread = fa - basis
    state = ((spread > thr) & (nf >= min_settle)).astype(np.int64)
    return {"i": idx, "t": t[idx], "ds": ds[idx], "fund_ann": fa, "n_settle": nf, "basis_ann": basis, "spread": spread, "state": state}


def state_at(dec_t: np.ndarray, dec_state: np.ndarray, t0: np.ndarray) -> np.ndarray:
    """State in force at each t0: the last decision with time <= t0 (0 before the first)."""
    j = np.searchsorted(dec_t, t0, side="right") - 1
    out = np.zeros(len(t0), dtype=np.int64)
    ok = j >= 0
    out[ok] = dec_state[j[ok]]
    return out


def switch_costs(dec_t: np.ndarray, dec_state: np.ndarray, roll_t: np.ndarray, roll_state: np.ndarray,
                 perp_bp: float = PERP_LEG_BP, cme_bp: float = CME_LEG_BP) -> tuple[np.ndarray, np.ndarray]:
    """Cost events (time, fraction of notional): each change of state costs one perp leg + one CME leg; each CME contract roll
    while holding CME costs two CME legs. The baseline (always perp) pays nothing; the first decision is a change iff it is CME."""
    prev = np.r_[0, dec_state[:-1]]
    ch = dec_state != prev
    ev_t = list(dec_t[ch])
    ev_c = [(perp_bp + cme_bp) / 1e4] * int(ch.sum())
    r = roll_state == 1
    ev_t += list(roll_t[r])
    ev_c += [2 * cme_bp / 1e4] * int(r.sum())
    o = np.argsort(np.asarray(ev_t, dtype=np.int64), kind="stable")
    return np.asarray(ev_t, dtype=np.int64)[o], np.asarray(ev_c, dtype=float)[o]


def month_key(t_ms: np.ndarray) -> np.ndarray:
    d = (np.asarray(t_ms, dtype=np.int64) // DAY).astype("datetime64[D]")
    return d.astype("datetime64[M]").astype(np.int64)


def v_month_sums(s: np.ndarray, e: np.ndarray, t1: np.ndarray, ct: np.ndarray, cc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per calendar month (of interval end / cost event): sum of savings net of costs, sum of elapsed days. Returns (months, num, den)."""
    mk = month_key(t1)
    mc = month_key(ct) if len(ct) else np.zeros(0, dtype=np.int64)
    u = np.unique(mk)
    num = np.array([s[mk == m].sum() - cc[mc == m].sum() for m in u], dtype=float)
    den = np.array([e[mk == m].sum() for m in u], dtype=float)
    return u, num, den


def v_cell(num: np.ndarray, den: np.ndarray, seed: int, B: int = V_NBOOT) -> dict:
    """Annualised net saving S = 365 sum(num) / sum(den); month-cluster bootstrap 90 % (5th / 95th pct) and CR1 t(G - 1) 90 %.
    pass iff S > 0 and both lower bounds > 0; contra iff both upper bounds < 0."""
    from scipy.stats import t as tdist

    G = len(num)
    if G < 3 or den.sum() <= 0:
        return {"months": int(G), "pass": False, "contra": False, "S": None}
    S = 365.0 * num.sum() / den.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    bs = 365.0 * num[idx].sum(1) / den[idx].sum(1)
    lb, ub = float(np.percentile(bs, 5)), float(np.percentile(bs, 95))
    m = num.sum() / den.sum()
    z = num - m * den
    se = 365.0 * math.sqrt(G / (G - 1) * float(z @ z)) / float(den.sum())
    q = float(tdist.ppf(0.95, G - 1))
    lbt, ubt = S - q * se, S + q * se
    return {"months": int(G), "days": float(den.sum()), "S": S, "lb90": lb, "ub90": ub, "cr1_se": se, "lb90_t": lbt, "ub90_t": ubt,
            "boot_sd": float(np.std(bs, ddof=1)), "p_boot": float((np.sum(bs <= 0) + 1) / (B + 1)),
            "pass": bool(S > 0 and lb > 0 and lbt > 0), "contra": bool(ub < 0 and ubt < 0)}


def v_verdicts(cells: dict, is_eras=("E1", "E2"), timing_ok: dict | None = None) -> dict:
    """IS supports iff every IS era passes (and, when timing_ok is given, beats its timing null); contradicts iff some IS era is
    contra; HO supports iff IS supports and HO passes; HO contradicts iff HO is contra; else inconclusive."""
    def ok(e):
        c = cells.get(e) or {}
        return bool(c.get("pass")) and (timing_ok is None or bool(timing_ok.get(e)))

    v_is = "supports" if all(ok(e) for e in is_eras) else ("contradicts" if any((cells.get(e) or {}).get("contra") for e in is_eras) else "inconclusive")
    h = cells.get("HO") or {}
    v_ho = "supports" if (v_is == "supports" and h.get("pass")) else ("contradicts" if h.get("contra") else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


# ============================================================================ stop width (pure, unit-tested)
def day_index(entry_ms: np.ndarray) -> np.ndarray:
    return (np.asarray(entry_ms, dtype=np.int64) // DAY).astype(np.int64)


def paired_day_sums(d0: np.ndarray, r0: np.ndarray, d1: np.ndarray, r1: np.ndarray) -> dict:
    """Per entry day (UTC day index) present in either arm: sum R and count for arm 0 (k 4.0) and arm 1 (k 4.4)."""
    days = np.unique(np.r_[d0, d1])
    i0 = np.searchsorted(days, d0)
    i1 = np.searchsorted(days, d1)
    n = len(days)
    return {"day": days, "s0": np.bincount(i0, weights=r0, minlength=n), "n0": np.bincount(i0, minlength=n).astype(float),
            "s1": np.bincount(i1, weights=r1, minlength=n), "n1": np.bincount(i1, minlength=n).astype(float)}


def block_ids(day: np.ndarray, L: int, origin: int) -> np.ndarray:
    return ((np.asarray(day, dtype=np.int64) - int(origin)) // int(L)).astype(np.int64)


def block_sums(P: dict, blk: np.ndarray) -> np.ndarray:
    """(G, 4) array of per-block (s0, n0, s1, n1)."""
    u, inv = np.unique(blk, return_inverse=True)
    G = len(u)
    return np.stack([np.bincount(inv, weights=P[k], minlength=G) for k in ("s0", "n0", "s1", "n1")], axis=1)


def d_stat(M: np.ndarray) -> float:
    """D = mean R (arm 1) - mean R (arm 0), ratios of sums over the rows of M (G, 4)."""
    s = M.sum(0)
    if s[1] <= 0 or s[3] <= 0:
        return float("nan")
    return float(s[2] / s[3] - s[0] / s[1])


def d_boot(M: np.ndarray, B: int, rng) -> np.ndarray:
    G = M.shape[0]
    idx = rng.integers(0, G, size=(B, G))
    S = M[idx].sum(1)                                   # (B, 4)
    with np.errstate(divide="ignore", invalid="ignore"):
        return S[:, 2] / S[:, 3] - S[:, 0] / S[:, 1]


def s_cell(M: np.ndarray, seed: int, B: int = S_NBOOT) -> dict:
    """Era cell: D with the block bootstrap 90 % interval (5th / 95th pct; the same blocks resampled for both arms).
    pass iff D > 0 and lb90 > 0; contra iff ub90 < 0."""
    if M.shape[0] < 10:
        return {"blocks": int(M.shape[0]), "pass": False, "contra": False, "D": None}
    D = d_stat(M)
    bs = d_boot(M, B, np.random.default_rng(seed))
    lb, ub = float(np.nanpercentile(bs, 5)), float(np.nanpercentile(bs, 95))
    s = M.sum(0)
    return {"blocks": int(M.shape[0]), "n0": int(s[1]), "n1": int(s[3]), "meanR0": float(s[0] / s[1]), "meanR1": float(s[2] / s[3]), "D": D,
            "lb90": lb, "ub90": ub, "boot_sd": float(np.nanstd(bs, ddof=1)), "p_boot": float((np.sum(bs <= 0) + 1) / (B + 1)),
            "pass": bool(D > 0 and lb > 0), "contra": bool(ub < 0)}


def s_verdicts(cells: dict, is_eras=S_IS) -> dict:
    v_is = ("supports" if all((cells.get(e) or {}).get("pass") for e in is_eras)
            else ("contradicts" if any((cells.get(e) or {}).get("contra") for e in is_eras) else "inconclusive"))
    h = cells.get("HO") or {}
    v_ho = "supports" if (v_is == "supports" and h.get("pass")) else ("contradicts" if h.get("contra") else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def swap_null(M: np.ndarray, n_sim: int, B: int, seed: int, shift_n1: float = 0.0) -> dict:
    """PS-1(d): exchange the arm labels of a random half of the blocks (arms exchangeable under H0), optionally add shift_n1 R per
    arm-1 trade (power), apply the cell rule; returns the pass / contra rates and the mean bootstrap sd."""
    rng = np.random.default_rng(seed)
    G = M.shape[0]
    npass = ncon = 0
    sds = []
    for _ in range(n_sim):
        sw = rng.random(G) < 0.5
        X = M.copy()
        X[sw, 0], X[sw, 2] = M[sw, 2], M[sw, 0]
        X[sw, 1], X[sw, 3] = M[sw, 3], M[sw, 1]
        if shift_n1:
            X[:, 2] = X[:, 2] + shift_n1 * X[:, 3]
        D = d_stat(X)
        bs = d_boot(X, B, rng)
        lb, ub = np.nanpercentile(bs, 5), np.nanpercentile(bs, 95)
        npass += bool(D > 0 and lb > 0)
        ncon += bool(ub < 0)
        sds.append(float(np.nanstd(bs, ddof=1)))
    return {"pass": npass / n_sim, "contra": ncon / n_sim, "boot_sd_mean": float(np.mean(sds)), "n_sim": n_sim}


# ============================================================================ IO, hashes, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/edge19" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/edge19/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed and the input files unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("EDGE19: premise.json missing (run the premise D-VENUE-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"EDGE19: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"EDGE19: input {rel} changed since the premise (RB-1)")
    return pr


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None and np.isfinite(v))
    out, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * v))
        out[k] = run
    return {k: out.get(k) for k in p}


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(p, 0.0), 1.0)) ** max(int(n), 1))


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("EDGE19",)) -> dict:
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
    root = Path(os.environ.get("EDGE19_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "edge19_ledger_root"))
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2026-12-30") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())


# ============================================================================ stop width: the calibrated reading (premise amendment)
S_BLOCKS2 = (1, 10, 30)                         # block lengths examined by the sign-flip variance check
S_NFLIP = 10_000


def swap_draws(M: np.ndarray, E: np.ndarray) -> np.ndarray:
    """D for each row of the boolean swap matrix E (n, G): arm labels exchanged on the blocks where E is True."""
    s0, n0, s1, n1 = (M[:, j] for j in range(4))
    Ef = E.astype(float)
    Nf = 1.0 - Ef
    S1 = Nf @ s1 + Ef @ s0
    N1 = Nf @ n1 + Ef @ n0
    S0 = Nf @ s0 + Ef @ s1
    N0 = Nf @ n0 + Ef @ n1
    with np.errstate(divide="ignore", invalid="ignore"):
        return S1 / N1 - S0 / N0


def flip_test(M: np.ndarray, rng, n_flip: int = S_NFLIP) -> dict:
    """Block label-swap randomisation test of D (exact under exchangeable arms within blocks): one-sided p_hi = P(D* >= D),
    p_lo = P(D* <= D). Registered reading: pass iff D > 0 and p_hi < 0.05; contra iff D < 0 and p_lo < 0.05."""
    D = d_stat(M)
    Dn = swap_draws(M, rng.random((n_flip, M.shape[0])) < 0.5)
    p_hi = float((1 + np.sum(Dn >= D)) / (n_flip + 1))
    p_lo = float((1 + np.sum(Dn <= D)) / (n_flip + 1))
    return {"D": D, "p_hi": p_hi, "p_lo": p_lo, "null_sd": float(np.nanstd(Dn, ddof=1)), "null_q95": float(np.nanpercentile(Dn, 95)),
            "pass": bool(D > 0 and p_hi < 0.05), "contra": bool(D < 0 and p_lo < 0.05)}


def flip_null_sim(M: np.ndarray, n_sim: int, n_flip: int, seed: int, shift_n1: float = 0.0) -> dict:
    """PS-1(d) of the flip reading: outer label swaps (null data) +shift_n1 R per arm-1 trade, inner flip_test; pass / contra rates."""
    rng = np.random.default_rng(seed)
    G = M.shape[0]
    npass = ncon = 0
    for _ in range(n_sim):
        sw = rng.random(G) < 0.5
        X = M.copy()
        X[sw, 0], X[sw, 2] = M[sw, 2], M[sw, 0]
        X[sw, 1], X[sw, 3] = M[sw, 3], M[sw, 1]
        if shift_n1:
            X[:, 2] = X[:, 2] + shift_n1 * X[:, 3]
        r = flip_test(X, rng, n_flip)
        npass += r["pass"]
        ncon += r["contra"]
    return {"pass": npass / n_sim, "contra": ncon / n_sim, "n_sim": n_sim, "n_flip": n_flip}


def flip_var(M: np.ndarray) -> float:
    """Sign-flip variance of D's numerator at this blocking (paired arms): sum over blocks of (s1 - s0)^2 / N^2 (magnitudes only)."""
    d = M[:, 2] - M[:, 0]
    N = M[:, 3].sum()
    return float((d @ d) / N ** 2) if N > 0 else float("nan")
