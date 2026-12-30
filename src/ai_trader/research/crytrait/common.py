"""CRYTRAIT shared pieces (IDEATION-13 2026-12-30b programme 5, charter v3): constants, guarded writes, the trait estimators
(weekend / weekday scale ratio, Lo-MacKinlay variance ratio), the verdict rule and the captured appends to the shared files.

Ids: D-CRYTRAIT-0 (premise outputs), TRT-WKND-COIN (primary), TRT-VR-COIN and the IP-1 later reads TRT-WKND-COIN-L and
TRT-VR-COIN-L (registered only when the premise's holdout power is below 0.5).

Measurement only. Inputs are read-only: the survivorship-free allperp daily klines (data/research/allperp), TRX's C-universe
bars (data/research/trx/bars/C_4h.parquet, point-in-time membership), the lake (Lake.read_asof, bybit LAST 1h; the 1h arm),
SIGAUD's daily table (RB-1) and the lake bars H-W1 reads (RB-1). Derived data go to data/research/crytrait/ (guarded).
Nothing is downloaded or deleted. config/, crates/, the lake, the archive, desk loops, the engine and pinned / frozen
functions (sigaud, tftrait, oldread, studies, verdicts, ideation13) are imported at most, never edited.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.tftrait import common as TC   # frozen estimators (spearman, resid, fisher, bootstrap, permutation, Holm, Sidak)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "crytrait"
CAP = OUT / "append"
ALLPERP = ROOT / "data" / "research" / "allperp"
C4H = ROOT / "data" / "research" / "trx" / "bars" / "C_4h.parquet"
VERSION = "crytrait.v1"
PROGRAMME = "CRYTRAIT"
SEED = 20261251
N_BOOT = 2000
N_PERM = 10_000
H1 = 3_600_000
H4 = 4 * H1
DAY = 86_400_000


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff
SEGMENTS = ("llm_in_sample", "clean_holdout")

# ---- halves (lo, mid, hi): half 1 = [lo, mid), half 2 = [mid, hi)
# daily allperp (TRT-WKND-COIN, the daily VR(5) arm, the 1h arm): the ideation's halves; allperp's last complete day is 2026-12-28
D_HALVES = {"llm_in_sample": (ms(2024, 12, 1), ms(2025, 9, 1), ms(2026, 7, 1)),
            "clean_holdout": (ms(2026, 7, 1), ms(2026, 10, 1), ms(2026, 12, 29))}
# TRX C 4h (TRT-VR-COIN): point-in-time membership starts 2025-01-01 (before it only the 23 survivor majors are members), so the
# llm_in_sample halves are two 9-month halves from 2025-01-01; C_4h's last bar opens 2026-12-18 16:00 UTC (closes 20:00)
V_HALVES = {"llm_in_sample": (ms(2025, 1, 1), ms(2025, 10, 1), ms(2026, 7, 1)),
            "clean_holdout": (ms(2026, 7, 1), ms(2026, 10, 1), ms(2026, 12, 18, 20))}

# ---- panel rules (fixed before any statistic)
CRYPTO_TYPES = ("", "innovation")          # allperp symbol types kept; stock / ETF / commodity / forex (TradFi) excluded
BURN_D = 7                                 # bars opening within 7 days of launch_ms are dropped (listing-day partial bars, price discovery)
SPEC_WK, SPEC_WD = 30, 60                  # the ideation's weekend / weekday day floors per half (D-ALLPERP-PIT's rule)
SPEC_VR = 120                              # the ideation's minimum returns per half for a variance ratio
FLOOR_SHARE = 0.75                         # floor = min(spec floor, ceil(0.75 x the half's calendar count)) (premise, from counts)
Q_4H, Q_2, Q_D = 6, 2, 5                   # VR(6) at 4h (one day), the VR(2) arm, VR(5) daily
YOUNG_D = 180                              # the young arm: age below 180 days at half 1's start

# ---- verdict rules (the ideation's H1 / contradiction bars)
TARGET = {"TRT-WKND-COIN": 0.2, "TRT-VR-COIN": 0.2}
LB_BAR = {"TRT-WKND-COIN": 0.1, "TRT-VR-COIN": 0.05}      # one-sided 90 % lower bound above this
CONTRA = {"TRT-WKND-COIN": 0.1, "TRT-VR-COIN": 0.05}      # contradicts iff the 95 % upper bounds (bootstrap and Fisher) are below
LEVEL = {"TRT-WKND-COIN": 0.10, "TRT-VR-COIN": 0.10}      # lower-10 %-bound rules
FAMILY = {"D-CRYTRAIT-0": "data_quality", "TRT-WKND-COIN": "TRAIT", "TRT-VR-COIN": "TRAIT", "TRT-WKND-COIN-L": "TRAIT",
          "TRT-VR-COIN-L": "TRAIT"}
PRIMARY = "TRT-WKND-COIN"
SECONDARIES = ("TRT-VR-COIN",)
IDS = (PRIMARY,) + SECONDARIES

# ---- later reads (IP-1; registered only if the premise's holdout power is below 0.5): the trait measured over an 18-month
# predictor window (2025-07-01 .. 2027-01-01, data seen by then) persists into a forward 6-month window (2027-01-01 .. 07-01)
L_WINDOWS = (ms(2025, 7, 1), ms(2027, 1, 1), ms(2027, 7, 1))
L_READ = ms(2027, 7, 8)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/crytrait" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/crytrait/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


jsonable = TC.jsonable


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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CRYTRAIT: premise.json missing (run the premise step D-CRYTRAIT-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"CRYTRAIT: premise checks did not pass (RB-1): {bad}")
    return pr


def floor(spec: int, calendar: int) -> int:
    """The registered floor: min(spec floor, ceil(0.75 x the half's calendar count))."""
    return int(min(spec, math.ceil(FLOOR_SHARE * calendar)))


def calendar_days(lo: int, hi: int) -> dict:
    """Calendar UTC days in [lo, hi): weekend (Saturday, Sunday) and weekday counts."""
    d = np.arange(-(-lo // DAY), -(-hi // DAY), dtype=np.int64)
    wk = ((d + 3) % 7) >= 5                # 1970-01-01 was a Thursday: (d + 3) % 7 gives Monday = 0
    return {"days": int(len(d)), "weekend": int(wk.sum()), "weekday": int((~wk).sum())}


def is_weekend(t_ms) -> np.ndarray:
    """UTC Saturday / Sunday of the bar's open time."""
    d = np.asarray(t_ms, np.int64) // DAY
    return ((d + 3) % 7) >= 5


# ============================================================================ trait estimators (unit-tested)
def wknd_ratio(r: np.ndarray, wk: np.ndarray) -> dict:
    """Weekend / weekday scale ratios of returns r: w_sq = ln(mean r^2 | weekend) - ln(mean r^2 | weekday) (the ideation's
    statistic) and w_abs = 2 [ln(mean |r| | weekend) - ln(mean |r| | weekday)] (the same variance ratio under a common shape,
    from mean absolute returns). NaN when a side is empty or has a zero mean (floors)."""
    r, wk = np.asarray(r, float), np.asarray(wk, bool)
    a, b = r[wk], r[~wk]
    out = {"n_wk": int(len(a)), "n_wd": int(len(b)), "w_sq": float("nan"), "w_abs": float("nan")}
    if len(a) == 0 or len(b) == 0:
        return out
    s_a, s_b = float(np.mean(a * a)), float(np.mean(b * b))
    m_a, m_b = float(np.mean(np.abs(a))), float(np.mean(np.abs(b)))
    if s_a > 0 and s_b > 0:
        out["w_sq"] = math.log(s_a) - math.log(s_b)
    if m_a > 0 and m_b > 0:
        out["w_abs"] = 2.0 * (math.log(m_a) - math.log(m_b))
    return out


def lo_mackinlay(r: np.ndarray, start: np.ndarray, q: int) -> dict:
    """Lo-MacKinlay (1988) overlapping variance ratio VR(q) with the bias-corrected variances and the
    heteroskedasticity-robust z*(q). r: returns in time order; start[i] True where r[i] does not follow r[i - 1] contiguously
    (a gap), so q-period sums and lag products never straddle a gap. Returns vr, ln_vr, z_star, n, windows."""
    r, start = np.asarray(r, float), np.asarray(start, bool)
    n = len(r)
    out = {"n": n, "vr": float("nan"), "ln_vr": float("nan"), "z_star": float("nan"), "windows": 0}
    if n < 2 * q + 2:
        return out
    e = r - r.mean()
    ss = float((e * e).sum())
    if ss <= 0:
        return out
    s_a = ss / (n - 1)
    run = np.cumsum(start.astype(np.int64)) if n else start
    if n:
        run = run - run[0]
    cs = np.concatenate([[0.0], np.cumsum(e)])
    idx = np.arange(q - 1, n)
    ok = run[idx - q + 1] == run[idx]
    w = int(ok.sum())
    if w < 2:
        return out
    sums = cs[idx + 1] - cs[idx - q + 1]
    m = q * w * (1.0 - q / n)
    s_c = float((sums[ok] ** 2).sum() / m)
    vr = s_c / s_a
    e2 = e * e
    theta = 0.0
    for j in range(1, q):
        t = np.arange(j, n)
        okj = run[t - j] == run[t]
        delta = n * float((e2[t] * e2[t - j])[okj].sum()) / (ss * ss)
        theta += (2.0 * (q - j) / q) ** 2 * delta
    out.update({"vr": vr, "ln_vr": math.log(vr) if vr > 0 else float("nan"), "windows": w,
                "z_star": (vr - 1.0) / math.sqrt(theta / n) if theta > 0 else float("nan")})
    return out


def vr_ar1(phi: float, q: int) -> float:
    """Population VR(q) of an AR(1) with coefficient phi: 1 + 2 sum_{j<q} (1 - j/q) phi^j."""
    return 1.0 + 2.0 * sum((1.0 - j / q) * phi ** j for j in range(1, q))


# ============================================================================ trait test and verdict rule (unit-tested)
def trait_test(b1, X1, b2, X2, hid: str, reps: int = N_BOOT, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """tftrait.common.halves_trait (SIGAUD's partial Spearman of the within-half OLS residuals on [1, controls], coin
    bootstrap with residuals recomputed per draw, residual permutation p, Fisher companions), then the registered rule:
    pass iff rho >= target and the coin bootstrap's P*(rho <= lb_bar) < 0.10 (the one-sided 90 % lower bound above lb_bar);
    contra iff the bootstrap 95th percentile and the Fisher ub95 are both below the contradiction bar."""
    t = TC.halves_trait(b1, X1, b2, X2, TARGET[hid], CONTRA[hid], lb_bar=LB_BAR[hid], reps=reps, n_perm=n_perm, seed=seed)
    return t | rule(t, hid)


def rule(t: dict, hid: str) -> dict:
    rho = t.get("rho")
    if rho is None or not np.isfinite(rho):
        return {"pass_": False, "contra": False, "decisive_p": None, "decisive_p_analytic": None, "verdict": "inconclusive"}
    bs, fl, fc = t.get("boot", {}), t.get("fisher_lb", {}), t.get("fisher_contra", {})
    dp, da = bs.get("p_le_bar"), fl.get("p_le_bar")
    pass_ = bool(rho >= TARGET[hid] and dp is not None and dp < LEVEL[hid])
    contra = bool(bs.get("p95") is not None and bs["p95"] < CONTRA[hid] and fc.get("ub95") is not None and fc["ub95"] < CONTRA[hid])
    return {"pass_": pass_, "contra": contra, "decisive_p": dp, "decisive_p_analytic": da,
            "verdict": "supports" if pass_ else "contradicts" if contra else "inconclusive"}


def residualise(y, X) -> np.ndarray:
    return TC.resid(np.asarray(y, float), np.asarray(X, float))


spearman = TC.spearman
holm = TC.holm
sidak = TC.sidak
power_trait = TC.power_trait


# ============================================================================ origin's registry and captured appends
origin_registry = TC.origin_registry


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("CRYTRAIT",)) -> dict:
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
