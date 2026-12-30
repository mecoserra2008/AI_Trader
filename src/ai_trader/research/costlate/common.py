"""COSTLATE shared pieces (IDEATION-15 2026-12-30d programme 3, charter v4): windows, read dates, the registered decision
rules (pure functions, unit-tested offline in tests/test_costlate.py), the frozen December base file, the write guard
(data/research/costlate/ only), power helpers and the captured appends to the shared research files.

Ids (all later reads of within-regime cost traits, registered before any 2027 data exists):
  AUD-SLIPT-P-L     per-tier peg slip in January vs the engine's 1.3 bp and COSTAUD's tier means (primary)
  AUD-ER-MEAS-L     the engine's E[R] leg costs vs the costs measured on the January 3 s tape (TOST, 0.02 R)
  OSA-TAKSLIP-L     December per-symbol taker slip vs the December tier mean as forecasts of January
  OSA-PEGCOST-L     the same for the per-coin peg cost
  TRT-SWEEP-SHARE-L December per-symbol sweep share ranks January's beyond cost level and tier
  D-COSTLATE-P      premise (RB-1 reproductions, D-JANFLOW-FEED, counts-only power), descriptive
  D-JANFLOW-FEED    are the January feeds being written; when does the lake prune reach January (descriptive)

Measurement only. Read-only on every input: data/lake (Lake.read_asof), data/archive/flow_3s (fallback reader for a day that
has left the lake), COSTAUD / COSTTRT / SWEEP / EXECCOST / PKTAUD stored outputs, data/sessions. Nothing is downloaded,
deleted, started or stopped; config/, crates/, the engine, desk loops and the pinned parent functions are imported at most.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "data" / "research" / "costlate"
CAP = OUT / "append"
VERSION = "costlate.v1"
PROGRAMME = "COSTLATE"
SEED = 20261250
N_BOOT = 2000
S3 = 3_000
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000

# ---- windows and read dates (IDEATION-15 section 6 ids 9, 10, 13, 14, 16; section 7 id 15)
BASE_LO = datetime(2026, 12, 1, tzinfo=UTC)               # December base = [12-01, 12-29): COSTAUD's END (its read was 12-29 06:30)
BASE_HI = datetime(2026, 12, 29, tzinfo=UTC)
J_WARM = datetime(2026, 12, 31, tzinfo=UTC)               # arrays (AS1 trailing window, previous-day tiers) start here
J_LO = datetime(2027, 1, 1, tzinfo=UTC)                   # decisions / entries / sessions in [J_LO, J_HI)
J_HI = datetime(2027, 2, 1, tzinfo=UTC)
J_TAIL = datetime(2027, 2, 1, 1, 0, tzinfo=UTC)           # 1 h of candles after J_HI: the last decisions' peg windows and chases
READ_FROM = datetime(2027, 2, 3, tzinfo=UTC)              # every read refuses before this
READ_BY = datetime(2027, 2, 10, tzinfo=UTC)               # scheduled 02-03 .. 02-09 (a later read is flagged 'late', not refused)
AS_OF_READ = datetime(2027, 2, 3, tzinfo=UTC)             # fixed point-in-time read time of every January input (known_ts <= this)
J_DAYS = 31
COVER_DAY_MIN = 25_920                                    # a January day is covered iff the median universe-L symbol has >= 90 % of 28,800 candles
COVER_SHARE = 0.90                                        # the reads are data-failed (inconclusive, run false) below 28 of 31 covered days

# ---- engine comparators (config/fees.yaml classes.crypto, config/risk.yaml live_small / paper_entry; the premise re-reads them)
ENGINE = {"maker": 2.0, "taker": 5.5, "slip": 2.0, "peg_slip": 1.3}

# ---- AUD-SLIPT-P-L
TIER_NAMES = ("liquid", "mid", "illiquid")
PEG_REF = {"liquid": 1.75, "mid": 3.32, "illiquid": 4.17}   # COSTAUD section 3 pegged-entry tier means (reproduced in the premise)
PEG_BAND = 1.0                                              # each tier's January mean within +-1 bp of PEG_REF
ALPHA = 0.05

# ---- OSA-TAKSLIP-L / OSA-PEGCOST-L (COSTTRT's units and forecast arm)
MIN_UNIT = 200                                             # observations per symbol-tier in the base and in January (COSTTRT MIN_TAKER / MIN_PEG)
MAE_BAR = 0.8
MIN_UNITS = 10

# ---- TRT-SWEEP-SHARE-L (SWEEP's trait statistic)
MIN_FILLS = 30
PARTIAL_POINT = 0.5
PARTIAL_LB = 0.3

# ---- AUD-ER-MEAS-L
ER_MARGIN = 0.02                                           # R (PKTAUD AUD-ER-MEAS's TOST margin)
MIN_CELL = 20                                              # units for a cell to count; the candidate cell is required only if it has >= 20 units
DEC_BACK_C = 10                                            # a unit's decision candle: the last usable 3 s candle closing at or before t, within 30 s

# ---- charter v4 prices (META4, research/PIPELINE.md charter v4): measurement kinds prior = min(analyst / 1.5, cap)
ANALYST = {"AUD-SLIPT-P-L": 0.65, "AUD-ER-MEAS-L": 0.55, "OSA-TAKSLIP-L": 0.75, "OSA-PEGCOST-L": 0.65, "TRT-SWEEP-SHARE-L": 0.60}
CAP_KIND = {"AUD-SLIPT-P-L": ("audit", 0.30), "AUD-ER-MEAS-L": ("audit", 0.30), "OSA-TAKSLIP-L": ("own structural", 0.20),
            "OSA-PEGCOST-L": ("own structural", 0.20), "TRT-SWEEP-SHARE-L": ("trait across regimes", 0.15)}
FAMILY = {"AUD-SLIPT-P-L": "FORECAST", "AUD-ER-MEAS-L": "DESKAUD", "OSA-TAKSLIP-L": "FORECAST", "OSA-PEGCOST-L": "FORECAST",
          "TRT-SWEEP-SHARE-L": "TRAIT", "D-COSTLATE-P": "OTHER", "D-JANFLOW-FEED": "OTHER"}
IDS = ("AUD-SLIPT-P-L", "AUD-ER-MEAS-L", "OSA-TAKSLIP-L", "OSA-PEGCOST-L", "TRT-SWEEP-SHARE-L")

BASE_FILE = HERE / "base_dec.json"
BASE_SHA256 = "b67c03ca62a1215214f0911a45b1e2ab3acec10f19f3f24a55962ed727602b5e"


def prior(hid: str) -> float:
    return round(min(ANALYST[hid] / 1.5, CAP_KIND[hid][1]), 3)


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/costlate" not in s:
        raise PermissionError(f"COSTLATE refuses to write {p} (outputs go to data/research/costlate/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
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
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def base() -> dict:
    """The frozen December base (written once by `premise freeze` before registration; sha256-pinned)."""
    got = sha_file(BASE_FILE)
    if got != BASE_SHA256:
        raise SystemExit(f"COSTLATE: base_dec.json changed since registration ({got})")
    return json.loads(BASE_FILE.read_text(encoding="utf-8"))


# ============================================================================ registered rules (unit-tested)
def coverage_rule(days_covered: int, n_days: int = J_DAYS) -> dict:
    """Data-failed (every read: inconclusive, run false) unless >= 90 % of January's days are covered."""
    share = days_covered / n_days if n_days else 0.0
    return {"days_covered": int(days_covered), "days": int(n_days), "share": share, "ok": bool(share >= COVER_SHARE)}


def slipt_rule(tiers: dict) -> dict:
    """AUD-SLIPT-P-L. tiers[name] = {mean, se, df, p_gt} (costaud.common.t_test on the two-way clustered mean vs 1.3 bp).
    Supports iff every tier has p_gt < 0.05 and |mean - PEG_REF| <= 1 bp; contradicts iff some tier's one-sided upper 95 %
    bound (mean + t_0.95(df) se) is below 1.3 bp; else inconclusive (also when a tier has no estimate)."""
    from scipy.stats import t as tt

    out, ok_all, contra = {}, True, False
    for name in TIER_NAMES:
        r = tiers.get(name) or {}
        m, se, df, p = r.get("mean"), r.get("se"), r.get("df"), r.get("p_gt")
        if m is None or se is None or df is None or p is None:
            out[name] = {"estimate": False}
            ok_all = False
            continue
        ub = m + float(tt.ppf(0.95, df)) * se
        above = p < ALPHA
        inside = abs(m - PEG_REF[name]) <= PEG_BAND
        out[name] = {"estimate": True, "mean": m, "ub95": ub, "p_gt": p, "above_1p3": bool(above), "inside_band": bool(inside),
                     "shift_vs_ref": m - PEG_REF[name], "contra": bool(ub < ENGINE["peg_slip"])}
        ok_all &= bool(above and inside)
        contra |= bool(ub < ENGINE["peg_slip"])
    v = "supports" if ok_all else ("contradicts" if contra else "inconclusive")
    return {"tiers": out, "verdict": v}


def mae_rule(m: dict) -> dict:
    """OSA-TAKSLIP-L / OSA-PEGCOST-L. m = costtrt.common.mae_arm(x_base, x_jan, tier_ref_base). Supports iff ratio < 0.8 and
    the unit-bootstrap 95th percentile of the ratio < 1; contradicts iff the 5th percentile > 0.8; inconclusive otherwise or
    with fewer than 10 units."""
    r, lo, hi, n = m.get("ratio"), m.get("ratio_p5"), m.get("ratio_p95"), m.get("n", 0)
    if r is None or not np.isfinite(r) or n < MIN_UNITS or lo is None or hi is None:
        return {"verdict": "inconclusive", "enough": False}
    sup = r < MAE_BAR and hi < 1.0
    con = lo > MAE_BAR
    return {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"), "enough": True, "ratio": r, "p5": lo, "p95": hi}


def sweep_rule(t: dict) -> dict:
    """TRT-SWEEP-SHARE-L. t = sweep.common.trait_test(December shares -> January shares | December cost level, tier).
    Supports iff partial >= 0.5 and both bootstraps' 10th percentiles of the partial > 0.3; contradicts iff both bootstraps'
    95th percentiles of the partial < 0.3 (trait_test's partial_contra); inconclusive otherwise or with fewer than 10 units."""
    n, par = t.get("n", 0), t.get("partial")
    if n < MIN_UNITS or par is None or not np.isfinite(par):
        return {"verdict": "inconclusive", "enough": False}
    lb = min(t["partial_unit"]["p10"], t["partial_day"]["p10"])
    sup = par >= PARTIAL_POINT and lb > PARTIAL_LB
    con = bool(t.get("partial_contra"))
    return {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"), "enough": True, "partial": par, "lb90": lb}


def er_rule(cells: dict) -> dict:
    """AUD-ER-MEAS-L. cells[name] = pktaud.common.tost(delta R, decision day, 0.02) for 'trend' and 'candidates'. Supports iff
    the trend cell (>= 20 units) passes and the candidate cell passes or has fewer than 20 units; contradicts iff a cell with
    >= 20 units has its fail flag (5-95 % band entirely outside +-0.02 R); inconclusive otherwise."""
    tr, ca = cells.get("trend") or {}, cells.get("candidates") or {}
    tr_ok = tr.get("n", 0) >= MIN_CELL
    ca_req = ca.get("n", 0) >= MIN_CELL
    sup = tr_ok and bool(tr.get("pass")) and (not ca_req or bool(ca.get("pass")))
    con = (tr_ok and bool(tr.get("fail"))) or (ca_req and bool(ca.get("fail")))
    return {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"), "trend_counted": tr_ok, "candidates_required": ca_req}


def delta_r(entry: float, stop: float, in_eng: float, out_eng: float, in_meas: float, out_meas: float) -> float:
    """Measured minus engine leg cost of one entry in R of the engine's sizing distance (|e - s| + e (in + out) / 1e4); legs in
    bp of the entry price (the E[R]-at-entry form: both legs on the entry notional)."""
    d = abs(entry - stop) + entry * (in_eng + out_eng) / 1e4
    return float(entry * ((in_meas - in_eng) + (out_meas - out_eng)) / 1e4 / d) if d > 0 else float("nan")


def verdict_data_failed(why: str) -> dict:
    return {"verdict": "inconclusive", "run": False, "data_failed": True, "why": why}


# ============================================================================ power helpers (premise)
def power_slipt(true_mean: float, se: float, df: int, ref: float) -> float:
    """P(t > t_0.95(df) vs 1.3 bp and |m - ref| <= 1 bp) with m ~ N(true_mean, se) (independent approximation)."""
    from scipy.stats import norm
    from scipy.stats import t as tt

    if not se or se <= 0:
        return float("nan")
    cut = ENGINE["peg_slip"] + float(tt.ppf(0.95, max(df, 1))) * se
    lo, hi = max(cut, ref - PEG_BAND), ref + PEG_BAND
    return float(max(norm.cdf((hi - true_mean) / se) - norm.cdf((lo - true_mean) / se), 0.0))


def power_ratio(true_ratio: float, se: float) -> float:
    """P(ratio < 0.8 and ratio + 1.645 se < 1) with ratio ~ N(true, se)."""
    from scipy.stats import norm

    cut = min(MAE_BAR, 1.0 - 1.6449 * se)
    return float(norm.cdf((cut - true_ratio) / se)) if se > 0 else float(true_ratio < cut)


def power_partial(rho: float, n: int, k: int = 3) -> float:
    """P(partial >= 0.5 and its 10th percentile > 0.3), Fisher z with the Spearman SE 1.06 / sqrt(n - 3 - k)."""
    from scipy.stats import norm

    if n - 3 - k < 1:
        return float("nan")
    se = 1.06 / math.sqrt(n - 3 - k)
    z = math.atanh(rho)
    cut = max(math.atanh(PARTIAL_POINT), math.atanh(PARTIAL_LB) + 1.2816 * se)
    return float(norm.sf((cut - z) / se))


def power_tost(true_mean: float, sd_unit: float, n: int, margin: float = ER_MARGIN, deff: float = 1.0) -> float:
    """P(TOST passes at 5 %) with mean ~ N(true, sd sqrt(deff / n))."""
    from scipy.stats import norm

    if n <= 1 or sd_unit <= 0:
        return float("nan")
    se = sd_unit * math.sqrt(deff / n)
    z = 1.6449
    return float(max(norm.cdf((margin - z * se - true_mean) / se) - norm.cdf((-margin + z * se - true_mean) / se), 0.0))


# ============================================================================ captured appends (diary / results) for the commit
def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("COSTLATE",)) -> dict:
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
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1:
        raise RuntimeError("diary capture picked up another writer's bytes; stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row
