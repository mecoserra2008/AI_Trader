"""XVLEG shared pieces (IDEATION-12 2026-12-30a programme 3, charter v3): constants, guarded writes, leg attribution of a
3 s perp / spot spike, cross-venue spike windows, consensus differences, inference helpers and the captured appends.

Ids: D-XVLEG-0 (premise outputs), REP-RV4-LEG-3S (primary), MEC-XV-ENTRY, TRT-BASISCTR-TF, MON-XV-NOCHASE (+ IP-1 later
reads registered with the block when the premise's power is below 0.5).

Measurement only. Inputs are read-only: UNTESTED-2's H-RV4 events and 3 s cache (data/research/untested2), the lake
(flow_3s one UTC day at a time through Lake.read_asof; bars; instruments), RELX's Binance USDT-M 1m klines
(data/research/relx/binance_klines_1m), MICROREP's xvenue minutes and spikes (data/research/microrep), XVBASIS's leg events
(data/research/xvbasis), COSTAUD's taker decision table (data/research/costaud/meas/full/taker), PKTAUD's WS16 trades and the
AI session timestamps (data/sessions; posting times only). Derived data go to data/research/xvleg/ (guarded). Nothing is
downloaded or deleted. config/, crates/, the lake, the archive, desk loops and pinned functions are imported at most.

Principle 1: no LLM decision is evaluated (session timestamps are used as posting times only, in a count).
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.microrep import common as MC

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "xvleg"
CAP = OUT / "append"
U2 = ROOT / "data" / "research" / "untested2"
MREP = ROOT / "data" / "research" / "microrep"
XVB = ROOT / "data" / "research" / "xvbasis"
TAKER = ROOT / "data" / "research" / "costaud" / "meas" / "full" / "taker"
PKT = ROOT / "data" / "research" / "pktaud"
KL = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
SESS = ROOT / "data" / "sessions"
VERSION = "xvleg.v1"
PROGRAMME = "XVLEG"
SEED = 20261231
N_BOOT = 2000
S3 = 3_000
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000

AS_OF = MC.AS_OF                                            # 2026-12-29 20:00 UTC: MICROREP's data cut (tape); lake reads at this as_of
CUT = MC.CUT

# ---- REP-RV4-LEG-3S (IDEATION-12 section 6.1): H-RV4's frozen events, 20 pairs, split
RV4_START = datetime(2026, 11, 7, tzinfo=UTC)
RV4_END = datetime(2026, 12, 29, tzinfo=UTC)
RV4_SPLIT = datetime(2026, 12, 3, tzinfo=UTC)               # H-RV4 Part A < 2026-12-03 <= Part B
SPOT = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "NEARUSDT", "PEPEUSDT", "ENAUSDT", "DOGEUSDT", "SUIUSDT",
        "TRUMPUSDT", "WLDUSDT", "UNIUSDT", "LINKUSDT", "BNBUSDT", "AAVEUSDT", "LITUSDT", "XAUTUSDT", "BEAMUSDT", "PUMPUSDT")
PERP_OF = {s: s for s in SPOT} | {"PEPEUSDT": "1000PEPEUSDT", "PUMPUSDT": "PUMPFUNUSDT"}
BINANCE_OF = {s: PERP_OF[s] for s in SPOT if s not in ("XAUTUSDT", "BEAMUSDT")}   # RELX klines (BEAM and XAUT not stored)
OFF_TAPE = ("AAVEUSDT", "BEAMUSDT", "BNBUSDT", "ENAUSDT", "LINKUSDT", "LITUSDT", "NEARUSDT", "PEPEUSDT", "PUMPUSDT",
            "TRUMPUSDT", "UNIUSDT", "WLDUSDT", "XAUTUSDT")  # the 13 pairs not on the xvenue tape
LEG_H = {5: 100, 15: 300, 60: 1200}                         # minutes -> 3 s candles; 60 registered
H0_LEG, MAT_LEG, S_BAR = 0.5, 1.0, 0.25                     # bp, bp, perp share
S_MIN_CLOSURE = 2.0                                         # bp: share only over spikes whose closure exceeds 2 bp
PLACEBO_MIN = 120                                           # placebo anchors 120 min before each anchor (pilot SEs only)

# ---- MEC-XV-ENTRY / MON-XV-NOCHASE (sections 6.6, 6.18): REP-RV4-XV7's spikes, the tape window and split
XV_START, XV_SPLIT, XV_END = MC.XV_START, MC.XV_SPLIT, MC.XV_END
VENUES_XV7 = MC.VENUES_XV7
REF_PASS = ("bs", "hl", "cb")                               # MEC-RV4-LEG's passing reference venues
REF_FAIL = ("ok", "up", "db")
COINS = MC.COINS
CONSENSUS_VENUES = ("bn", "ok", "cb", "hl", "up", "db")    # every tape venue except Bybit's own (perp, spot), as XVBASIS
CONSENSUS_MIN = 3
ENTRY_H = (5, 15, 60)                                       # minutes; 60 registered
WIN_CAP = 60                                                # a spike window lasts at most 60 minutes (the spike's own horizon)
CLOSE_FRAC = 0.5                                            # closed once the gap is below half the spike threshold
DEFER_MAX = 15                                              # MON-XV-NOCHASE: defer at most 15 minutes, then taker
H0_ENTRY, MAT_ENTRY = 0.5, 1.5                              # bp of consensus-relative entry cost
H0_NOCHASE, MAT_NOCHASE = 0.0, 1.0                          # bp of saving
ENTRY_ASSUMED = 2.0                                         # bp: the effect for the power statement (MEC-RV4-LEG's relative leg 2-3 bp)

# ---- TRT-BASISCTR-TF (section 6.11)
TF_A = (datetime(2026, 11, 5, tzinfo=UTC), datetime(2026, 12, 2, tzinfo=UTC))
TF_B = (datetime(2026, 12, 2, tzinfo=UTC), datetime(2026, 12, 29, tzinfo=UTC))
TF_MIN_H = 100                                              # hours with a basis per part
RHO_H0, RHO_MAT = 0.3, 0.5
TF_EXCLUDED = ("SPYUSDT",)                                  # TFRISK

FAMILY = {"D-XVLEG-0": "OTHER", "REP-RV4-LEG-3S": "relative_value", "MEC-XV-ENTRY": "relative_value", "TRT-BASISCTR-TF": "TRAIT",
          "MON-XV-NOCHASE": "execution", "MEC-XV-ENTRY-L": "relative_value", "TRT-BASISCTR-TF-L": "TRAIT"}
PRIMARY = "REP-RV4-LEG-3S"
SECONDARIES = ("MEC-XV-ENTRY", "TRT-BASISCTR-TF", "MON-XV-NOCHASE")


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/xvleg" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/xvleg/)")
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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gate(keys=("all_pass",)) -> dict:
    """RB-1: refuse to run a test before the premise output exists with every gating check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("XVLEG: premise.json missing (run the premise step D-XVLEG-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    for k in keys:
        if not pr.get(k):
            raise SystemExit(f"XVLEG: premise check {k} did not pass (RB-1)")
    return pr


def part_of(t_ms, split: datetime) -> np.ndarray:
    return np.where(np.asarray(t_ms, np.int64) < ms(split), "A", "B")


# ============================================================================ perp / spot legs (unit-tested)
def tau0(event_ms) -> np.ndarray:
    """The first minute boundary at or after the close of the event's 3 s candle (candle [ms, ms + 3 s))."""
    c = np.asarray(event_ms, np.int64) + S3
    return -((-c) // MIN) * MIN


def ps_legs(exc_bp, p0, p1, s0, s1) -> dict[str, np.ndarray]:
    """Absolute legs of a perp / spot spike between two times. exc_bp = b - mu with b = ln perp - ln spot (> 0 = perp rich).
      C_perp  = -sign(exc) x 1e4 ln(p1 / p0)   the perp's move toward the spot (bp)
      C_spot  = +sign(exc) x 1e4 ln(s1 / s0)   the spot's move toward the perp
      closure = C_perp + C_spot = sign(exc) x 1e4 (b0 - b1)
    NaN where an input is missing or non-positive."""
    s = np.sign(np.asarray(exc_bp, float))
    a = [np.asarray(x, float) for x in (p0, p1, s0, s1)]
    a = [np.where(np.isfinite(x) & (x > 0), x, np.nan) for x in a]
    with np.errstate(invalid="ignore", divide="ignore"):
        dp = 1e4 * np.log(a[1] / a[0])
        ds = 1e4 * np.log(a[3] / a[2])
    cp, cs = -s * dp, s * ds
    return {"C_perp": cp, "C_spot": cs, "closure": cp + cs}


def ps_rel_legs(exc_bp, p0, p1, s0, s1, r0, r1) -> dict[str, np.ndarray]:
    """Legs relative to a reference price r (Binance USDT-M perp of the same coin), all three read at the same two times:
      C_perp_rel = -sign(exc) x (1e4 ln(p1 / p0) - 1e4 ln(r1 / r0))
      C_spot_rel = +sign(exc) x (1e4 ln(s1 / s0) - 1e4 ln(r1 / r0))
      C_perp_rel + C_spot_rel = the same closure as ps_legs (the reference cancels). NaN where any input is missing."""
    L = ps_legs(exc_bp, p0, p1, s0, s1)
    s = np.sign(np.asarray(exc_bp, float))
    r = [np.where(np.isfinite(np.asarray(x, float)) & (np.asarray(x, float) > 0), np.asarray(x, float), np.nan) for x in (r0, r1)]
    with np.errstate(invalid="ignore", divide="ignore"):
        dr = 1e4 * np.log(r[1] / r[0])
    cp = L["C_perp"] + s * dr
    cs = L["C_spot"] - s * dr
    return {"C_perp_rel": cp, "C_spot_rel": cs, "closure": cp + cs}


def perp_share(c_perp, closure, min_closure: float = S_MIN_CLOSURE) -> dict:
    """S = sum C_perp / sum closure over events with closure > min_closure (bp); None when no event qualifies."""
    c, z = np.asarray(c_perp, float), np.asarray(closure, float)
    k = np.isfinite(c) & np.isfinite(z) & (z > min_closure)
    if not k.any():
        return {"n": 0, "S": None}
    return {"n": int(k.sum()), "S": float(c[k].sum() / z[k].sum()), "sum_C": float(c[k].sum()), "sum_closure": float(z[k].sum())}


# ============================================================================ cross-venue spike windows (unit-tested)
def window_end(i_s: int, exc_bp: float, mad_bp: float, b: np.ndarray, cap: int = WIN_CAP, frac: float = CLOSE_FRAC,
               k: float = MC.XV_K, floor_bp: float = MC.XV_FLOOR_BP) -> int:
    """Exclusive end of a spike window on a 1-minute grid. The spike at minute i_s has excursion exc = b_s - med_s and
    threshold thr = max(k x MAD_s, floor). The window is open at i_s and closes at the first minute u in (i_s, i_s + cap]
    with sign(exc) x (b_u - med_s) < frac x thr (minutes with b missing keep it open); if none, it ends at i_s + cap."""
    thr = max(k * mad_bp, floor_bp)
    med = b[i_s] - exc_bp
    s = 1.0 if exc_bp > 0 else -1.0
    hi = min(i_s + cap, len(b) - 1)
    for u in range(i_s + 1, hi + 1):
        x = b[u]
        if np.isfinite(x) and s * (x - med) < frac * thr:
            return u
    return i_s + cap


def adverse(side: int, exc_bp: float) -> bool:
    """A buy is adverse when the Bybit perp is rich against the spiking venue (venue cheap: exc < 0); a sell when exc > 0."""
    return (side > 0 and exc_bp < 0) or (side < 0 and exc_bp > 0)


def cons_diff(B0: np.ndarray, B1: np.ndarray, min_n: int = CONSENSUS_MIN) -> tuple[np.ndarray, np.ndarray]:
    """(m_0 - m_1, n): m = the median of b_k = 1e4 ln(mid_k / mid_Bybit) over the venues valid at both times (>= min_n,
    else NaN). 1e4 [ln by_1 / by_0 - ln cons_1 / cons_0] = m_0 - m_1 (the consensus log price minus Bybit's)."""
    import warnings

    B0, B1 = np.atleast_2d(np.asarray(B0, float)), np.atleast_2d(np.asarray(B1, float))
    ok = np.isfinite(B0) & np.isfinite(B1)
    n = ok.sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m0 = np.nanmedian(np.where(ok, B0, np.nan), axis=1)
        m1 = np.nanmedian(np.where(ok, B1, np.nan), axis=1)
    d = np.where(n >= min_n, m0 - m1, np.nan)
    return d, n


# ============================================================================ inference
seg_test = MC.seg_test
overall = MC.overall
holm = MC.holm
sidak = MC.sidak
cr1_ratio = MC.cr1_ratio


def power_mean(true: float, se: float, h0: float, material: float, alpha: float = 0.05) -> float:
    """P(p(mean > h0) < alpha and mean >= material) with mean_hat ~ N(true, se)."""
    from scipy.stats import norm

    if not se or se <= 0 or not np.isfinite(se):
        return float("nan")
    cut = max(material, h0 + norm.isf(alpha) * se)
    return float(norm.sf((cut - true) / se))


def power_trait(rho: float, n: int, rho_h0: float = RHO_H0, rho_mat: float = RHO_MAT) -> float:
    """P(rho_hat >= rho_mat and Fisher lb90 > rho_h0) with atanh(rho_hat) ~ N(atanh(rho), 1 / sqrt(n - 3))."""
    from scipy.stats import norm

    se = 1.0 / math.sqrt(max(n - 3, 1))
    cut = max(math.atanh(rho_mat), math.atanh(rho_h0) + 1.6448536269514722 * se)
    return float(norm.sf((cut - math.atanh(rho)) / se))


def cluster_sums(values, keys) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster sums and counts of the finite values (keys: an array of hashable cluster labels)."""
    v = np.asarray(values, float)
    k = np.asarray(keys)
    f = np.isfinite(v)
    v, k = v[f], k[f]
    if len(v) == 0:
        return np.zeros(0), np.zeros(0)
    u, inv = np.unique(k, return_inverse=True)
    s = np.bincount(inv, weights=v, minlength=len(u))
    n = np.bincount(inv, minlength=len(u)).astype(float)
    return s, n


def seg_rule(values, keys, h0: float, material: float, seed: int) -> dict:
    s, n = cluster_sums(values, keys)
    r = seg_test(s, n, h0, material, seed=seed)
    r["events"] = int(n.sum())
    return r


# ============================================================================ origin's registry (record() patch) and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    return MC.origin_registry(rev)


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("XVLEG",)) -> dict:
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
