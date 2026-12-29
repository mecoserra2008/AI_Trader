"""XVBASIS shared pieces (IDEATION-11 2026-12-29k programme 4, charter v3): constants, guarded writes, the leg attribution
of a cross-venue spike, the venue 5m series for the D3 replication, inference helpers and the captured appends.

Ids: D-XVBASIS-0 (premise outputs), MEC-RV4-LEG (primary), TRT-BASISCTR, REP-D3SE-XV, REP-D3SE-XV-L (IP-1 later read).

Measurement only. Inputs are read-only: MICROREP's xvenue minutes and spike events (data/research/microrep/xv_minutes.parquet,
xv_events.parquet; rebuilt and checked in the premise), the xvenue journal data/journal/xvenue (venue mids re-extracted at
float64), the local desk archive research/desk/<date>/<HHMM>/xs.json (TRT-BASISSD's reader), the live gate's own 1m cache
data/live/gates_cache and lake liquidations (GATEAUD's replay, read-only). Derived data go to data/research/xvbasis/
(guarded). Nothing is downloaded or deleted. config/, crates/, the lake, the live gate, desk loops and pinned functions are
imported at most, never edited.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.microrep import common as MC

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "xvbasis"
CAP = OUT / "append"
MREP = ROOT / "data" / "research" / "microrep"
XVJ = ROOT / "data" / "journal" / "xvenue"
VERSION = "xvbasis.v1"
PROGRAMME = "XVBASIS"
SEED = 20261230
N_BOOT = 2000
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000

AS_OF = MC.AS_OF                                            # 2026-12-29 20:00 UTC: MICROREP's data cut (tape, snapshots)
CUT = MC.CUT

# ---- MEC-RV4-LEG (IDEATION-11 section 6.10): REP-RV4-XV7's frozen spikes and split
XV_START, XV_SPLIT, XV_END = MC.XV_START, MC.XV_SPLIT, MC.XV_END
VENUES_XV7 = MC.VENUES_XV7
COINS = MC.COINS
LEG_H = (5, 15, 60)                                         # minutes after the spike minute; 60 is registered
H0_LEG, MATERIAL_LEG = 1.0, 2.0                             # bp
S_MIN_CLOSURE = 2.0                                         # bp: Bybit share only over spikes whose closure exceeds 2 bp
SIG_WIN_D, SIG_MIN_OBS = 7, 72                              # trailing 7 days of hourly Bybit returns (>= 72) for the R-cost arm

# ---- TRT-BASISCTR (section 6.8): TRT-BASISSD's reader, split, eligibility
BS_A, BS_B = MC.BS_A, MC.BS_B
RHO_H0, RHO_MAT = 0.3, 0.5

# ---- REP-D3SE-XV (section 6.14)
D3_START = datetime(2026, 11, 20, tzinfo=UTC)              # 5 days of tape before the first scored bin (the live 5-day rule)
D3_END = datetime(2026, 12, 29, tzinfo=UTC)                # the gate cache holds complete days to 2026-12-28
D3_SPLIT = XV_SPLIT                                         # Part A bins < 2026-12-08 <= Part B
D3_VENUE, D3_ARM, D3_PILOT = "hl", "ok", "bn"
D3_ASSUMED_R = 2.0                                          # effect for the power statement (H-AUD-D3 Part B 2.00; D3X 2.5)
POOL_COINS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "SUI", "HYPE")
FALLBACK_COINS = ("ZEC", "KAVA", "SOPH", "RARE")
PROXY_SCORE_MIN = 420                                       # gates.build: proxy entries need a >= 3-print minute in the last 7 h

FAMILY = {"D-XVBASIS-0": "OTHER", "MEC-RV4-LEG": "relative_value", "TRT-BASISCTR": "TRAIT", "REP-D3SE-XV": "jumps", "REP-D3SE-XV-L": "jumps"}
PRIMARY = "MEC-RV4-LEG"
SECONDARIES = ("TRT-BASISCTR", "REP-D3SE-XV")


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/xvbasis" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/xvbasis/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


jsonable = MC.jsonable


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate(keys=("all_pass",)) -> dict:
    """RB-1: refuse to run a test before the premise output exists with every gating check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("XVBASIS: premise.json missing (run the premise step D-XVBASIS-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    for k in keys:
        if not pr.get(k):
            raise SystemExit(f"XVBASIS: premise check {k} did not pass (RB-1)")
    return pr


def part_of(t_ms, split: datetime = XV_SPLIT) -> np.ndarray:
    return np.where(np.asarray(t_ms, np.int64) < ms(split), "A", "B")


# ============================================================================ leg attribution (unit-tested)
def legs(exc_bp, b_t, b_h, mid_by_t, mid_by_h) -> dict[str, np.ndarray]:
    """Leg attribution of a spike on b = 1e4 ln(mid_v / mid_by) between the spike minute t and t + h.
    exc_bp = b_t - med_t (REP-RV4-XV7's excursion; > 0 = venue rich / Bybit cheap). With e0 = -exc (the Bybit-minus-venue
    excursion, > 0 = Bybit rich):
      C_by = -sign(e0) x 1e4 ln(mid_by,t+h / mid_by,t)   the Bybit perp's move toward the other venue (bp)
      C_v  = +sign(e0) x 1e4 ln(mid_v,t+h / mid_v,t)     the other venue's move toward Bybit, with 1e4 dln mid_v = db + 1e4 dln mid_by
      closure = C_by + C_v = sign(exc) x (b_t - b_t+h)    the gap's own closure from the spike minute (bp)
    NaN where any input is missing."""
    exc, bt, bh = (np.asarray(x, float) for x in (exc_bp, b_t, b_h))
    mt, mh = np.asarray(mid_by_t, float), np.asarray(mid_by_h, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        dby = 1e4 * np.log(mh / mt)
    dv = (bh - bt) + dby
    s = np.sign(exc)
    c_by = s * dby
    c_v = -s * dv
    return {"C_by": c_by, "C_v": c_v, "closure": c_by + c_v}


CONSENSUS_VENUES = ("bn", "ok", "cb", "hl", "up", "db")    # the market reference: every tape venue except Bybit's own (perp, spot)
CONSENSUS_MIN = 3                                           # >= 3 venues valid at t and t + h (a median of 2 is their mean; set on the Binance pilot's venue counts)


def consensus_legs(exc_bp, b_v_t, b_v_h, B_t: np.ndarray, B_h: np.ndarray, min_n: int = CONSENSUS_MIN) -> dict[str, np.ndarray]:
    """Legs relative to the rest of the market. B_t / B_h: (events x K) b_k = 1e4 ln(mid_k / mid_by) of the consensus venues
    (the spiking venue excluded by the caller, NaN where invalid) at t and t + h. Per event the set S = venues valid at both
    times (>= min_n), m = the median of b_k over S at each time (the consensus log price minus Bybit's, in bp):
      C_by_rel = sign(exc) x (m_t - m_t+h)                       Bybit's move toward the venue, relative to the consensus
      C_v_rel  = sign(exc) x ((b_v,t - m_t) - (b_v,t+h - m_t+h))  the venue's move toward Bybit, relative to the consensus
      C_by_rel + C_v_rel = closure (the same closure as legs()).
    The common market move over [t, t + h] cancels in both. NaN where S has fewer than min_n venues."""
    exc = np.asarray(exc_bp, float)
    Bt, Bh = np.atleast_2d(np.asarray(B_t, float)), np.atleast_2d(np.asarray(B_h, float))
    ok = np.isfinite(Bt) & np.isfinite(Bh)
    n = ok.sum(axis=1)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mt = np.nanmedian(np.where(ok, Bt, np.nan), axis=1)
            mh = np.nanmedian(np.where(ok, Bh, np.nan), axis=1)
    good = n >= min_n
    mt, mh = np.where(good, mt, np.nan), np.where(good, mh, np.nan)
    s = np.sign(exc)
    cby = s * (mt - mh)
    cv = s * ((np.asarray(b_v_t, float) - mt) - (np.asarray(b_v_h, float) - mh))
    return {"C_by_rel": cby, "C_v_rel": cv, "closure_rel": cby + cv, "n_consensus": n}


def bybit_share(c_by, closure, min_closure: float = S_MIN_CLOSURE) -> dict:
    """S = sum C_by / sum closure over events with closure > min_closure (bp); None when no event qualifies."""
    c, z = np.asarray(c_by, float), np.asarray(closure, float)
    k = np.isfinite(c) & np.isfinite(z) & (z > min_closure)
    if not k.any():
        return {"n": 0, "S": None}
    return {"n": int(k.sum()), "S": float(c[k].sum() / z[k].sum()), "sum_C_by": float(c[k].sum()), "sum_closure": float(z[k].sum())}


# ============================================================================ venue 5m series (unit-tested)
def venue_minutes(t_ms: np.ndarray, mid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tape minutes of one venue-coin -> (minute index, close, n3): a minute is valid (n3 = 20, i.e. >= the gate's 17) iff
    its mid is finite and > 0 (no poll error); invalid minutes carry n3 = 0 and NaN close (gates.five_minute then leaves
    every 5m return touching them undefined)."""
    t = np.asarray(t_ms, np.int64)
    m = np.asarray(mid, float)
    ok = np.isfinite(m) & (m > 0)
    return t // MIN, np.where(ok, m, np.nan), np.where(ok, 20, 0).astype(int)


def venue_bins(t_ms: np.ndarray, mid: np.ndarray, end_ms: int, name: str) -> dict[str, np.ndarray]:
    """The gate's own outcome and baseline on a venue's mids: gates.five_minute 5m grid, gates.self_series (LM 5m jump y =
    |r / f| / sigma_bv > 4.3046 and the M4b baseline mu, point in time) and ws05_tails.lm_detect's z (finite = a valid
    5m return with a spot vol). Returns bin_ms, y, mu, z_ok."""
    from ai_trader.live import gates as G
    from ai_trader.research.ws05_tails import Series, lm_detect

    mn, cl, n3 = venue_minutes(t_ms, mid)
    keep = mn * MIN < end_ms
    mn, cl, n3 = mn[keep], cl[keep], n3[keep]
    if len(mn) < 288 * 5:
        return {"bin_ms": np.array([], np.int64), "y": np.array([]), "mu": np.array([]), "z_ok": np.array([], bool)}
    bt, r5 = G.five_minute(mn, cl, n3, int(end_ms // MIN) - 1)
    ss = G.self_series(bt, r5, name)
    s = lm_detect(Series(f"{name}_flow5m", bt, r5, 288))
    return {"bin_ms": bt.astype(np.int64), "y": ss["y"], "mu": ss["mu"], "z_ok": np.isfinite(s.z)}


def power_ratio(r_true: float, se_ln: float, thr: float, alpha: float = 0.05) -> float:
    """P(lb95 > 1 and R_hat >= thr) with ln R_hat ~ N(ln r_true, se_ln): the part rule's power."""
    from scipy.stats import norm

    if not se_ln or se_ln <= 0 or not np.isfinite(se_ln):
        return float("nan")
    cut = max(math.log(thr), norm.isf(alpha) * se_ln)
    return float(norm.sf((cut - math.log(r_true)) / se_ln))


def power_mean(true: float, se: float, h0: float, material: float, alpha: float = 0.05) -> float:
    """P(p(mean > h0) < alpha and mean >= material) with mean_hat ~ N(true, se): the leg part rule's power."""
    from scipy.stats import norm

    if not se or se <= 0:
        return float("nan")
    cut = max(material, h0 + norm.isf(alpha) * se)
    return float(norm.sf((cut - true) / se))


def power_trait(rho: float, n: int, rho_h0: float = RHO_H0, rho_mat: float = RHO_MAT) -> float:
    """P(rho_hat >= rho_mat and Fisher lb90 > rho_h0) with atanh(rho_hat) ~ N(atanh(rho), 1 / sqrt(n - 5))."""
    from scipy.stats import norm

    se = 1.0 / math.sqrt(max(n - 5, 1))
    cut = max(math.atanh(rho_mat), math.atanh(rho_h0) + 1.6448536269514722 * se)
    return float(norm.sf((cut - math.atanh(rho)) / se))


# ============================================================================ reused inference (MICROREP / D3X / TFRISK)
seg_test = MC.seg_test
overall = MC.overall
holm = MC.holm
sidak = MC.sidak
cr1_ratio = MC.cr1_ratio


def delta_ratio(num, den, theta0: float = 1.0) -> dict:
    from ai_trader.research.d3x.common import delta_ratio as _d

    return _d(np.asarray(num, float), np.asarray(den, float), theta0)


def mh_rr(y, el, strata) -> tuple[float, float | None]:
    from ai_trader.research.tfrisk.stats import mh_rr as _m

    return _m(np.asarray(y, bool), np.asarray(el, bool), np.asarray(strata))


# ============================================================================ origin's registry (record() patch) and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    return MC.origin_registry(rev)


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("XVBASIS",)) -> dict:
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
