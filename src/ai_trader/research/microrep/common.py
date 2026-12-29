"""MICROREP shared pieces (IDEATION-10 2026-12-29j programme 2, charter v3): constants, guarded writes, the streaming port
of H-AS1's frozen markout, the cross-venue spike rules, inference helpers and the captured appends to the shared files.

Ids: D-MICROREP-0 (premise outputs), REP-AS1-SPOT (primary), REP-AS1-MID, REP-RV4-XV7, TRT-BASISSD, TRT-RV4HL.

Measurement only. Inputs are read-only: flow_3s through Lake.read_asof one UTC day partition at a time (untested2.flow3s
.DayPart), UNTESTED-2's 3 s cache data/research/untested2/f3 (the parents' own sample, for the RB-1 reproductions),
COSTAUD's turnover / rank table data/research/costaud/turnover.parquet (tier inputs), the xvenue journal
data/journal/xvenue and the committed desk snapshots research/desk/<date>/<HHMM>/xs.json. Derived data go to
data/research/microrep/ (guarded). Nothing is downloaded or deleted. config/, crates/, the lake, the archive, the engine,
desk loops and the pinned functions (untested2.flow3s.as1 / rv4 / roll_stats, repl.as1f) are imported at most, never edited.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "microrep"
CAP = OUT / "append"
U2 = ROOT / "data" / "research" / "untested2"
XVJ = ROOT / "data" / "journal" / "xvenue"
VERSION = "microrep.v1"
PROGRAMME = "MICROREP"
SEED = 20261229
N_BOOT = 2000
S3 = 3_000
H1 = 3_600_000
DAY = 86_400_000
MIN = 60_000

AS_OF = datetime(2026, 12, 29, 20, 0, tzinfo=UTC)          # fixed lake / journal read time (data cut)
CUT = datetime(2026, 7, 1, tzinfo=UTC)                     # research.knowledge_cutoff (every sample here is after it)

# ---- AS1 (H-AS1's window and split; untested2.flow3s START / END / PART_B)
START = datetime(2026, 11, 7, tzinfo=UTC)
END = datetime(2026, 12, 29, tzinfo=UTC)
PART_B = datetime(2026, 12, 3, tzinfo=UTC)
PILOT_DAY = datetime(2026, 12, 29, tzinfo=UTC)             # outside the window: pilot standard errors only
AS_H = {3: 1, 30: 10, 60: 20, 300: 100}                    # horizon s -> candles (untested2.flow3s.AS_H)
W_OFI, WMIN_OFI, Z_OFI = 1200, 600, 2.0
K_CARRY = 1300                                             # 1,200 trailing candles + 100 markout look-back
H_MAX = 100
MATERIAL_SPOT_BP = 0.2                                     # REP-AS1-SPOT point condition (pre-stated, smaller than the perps')

# ---- XV7 / RV4HL (IDEATION-10 section 6.8 / 6.17)
XV_START = datetime(2026, 11, 15, tzinfo=UTC)
XV_SPLIT = datetime(2026, 12, 8, tzinfo=UTC)               # Part A 11-15 .. 12-07, Part B 12-08 .. 12-29
XV_END = AS_OF                                             # minutes with ts < 2026-12-29 20:00 UTC
VENUES_XV7 = ("ok", "cb", "hl", "db", "bs", "up")          # OKX, Coinbase, Hyperliquid, Deribit, Bybit spot, Upbit (USDT via usdt_krw)
VENUES_ALL = ("bn", "bs", "cb", "db", "hl", "ok", "up")    # every non-reference venue on the tape (Binance = pilot / RV4HL)
COINS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "SUI", "HYPE", "ZEC", "KAVA", "SOPH", "RARE")
XV_WIN, XV_MINWIN, XV_K, XV_FLOOR_BP, XV_SEP, XV_HZ = 60, 30, 3.0, 5.0, 60, 60
H0_XV, MATERIAL_XV = 0.5, 0.6
RV4HL_MIN_EVENTS = 10
RHO_MIN_RV4HL = 0.3

# ---- TRT-BASISSD (IDEATION-10 section 6.15)
BS_A = (datetime(2026, 12, 6, tzinfo=UTC), datetime(2026, 12, 18, tzinfo=UTC))
BS_B = (datetime(2026, 12, 18, tzinfo=UTC), AS_OF)
BS_MIN_OBS = 100
RHO_MIN_BASIS = 0.3

FAMILY = {"D-MICROREP-0": "OTHER", "REP-AS1-SPOT": "adverse_selection", "REP-AS1-MID": "adverse_selection",
          "REP-RV4-XV7": "relative_value", "TRT-BASISSD": "TRAIT", "TRT-RV4HL": "TRAIT"}
PRIMARY = "REP-AS1-SPOT"
SECONDARIES = ("REP-AS1-MID", "REP-RV4-XV7", "TRT-BASISSD", "TRT-RV4HL")
TRADFI_TYPES = ("stock", "ETF", "commodity", "forex")


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/microrep" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/microrep/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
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
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate(keys=("all_pass",)) -> dict:
    """RB-1: refuse to run a test before the premise output exists with every gating check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("MICROREP: premise.json missing (run the premise step D-MICROREP-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    for k in keys:
        if not pr.get(k):
            raise SystemExit(f"MICROREP: premise check {k} did not pass (RB-1)")
    return pr


# ============================================================================ H-AS1 streaming port (unit-tested)
def roll_stats(x: np.ndarray, w: int, min_n: int):
    from ai_trader.research.untested2.flow3s import roll_stats as _rs   # H-AS1's frozen helper

    return _rs(x, w, min_n)


def day_grid(day_ms: int, t_ms: np.ndarray, cols: dict[str, np.ndarray], n: int = 28_800) -> tuple[dict[str, np.ndarray], int]:
    """Place one symbol-day's candles on the 3 s grid of the day (NaN where missing). Returns (arrays, off-grid rows)."""
    off = (np.asarray(t_ms, np.int64) - int(day_ms))
    okg = (off % S3 == 0) & (off >= 0) & (off < n * S3)
    idx = (off[okg] // S3).astype(np.int64)
    out = {}
    for k, v in cols.items():
        a = np.full(n, np.nan)
        a[idx] = np.asarray(v, float)[okg]
        out[k] = a
    return out, int((~okg).sum())


def as1_inputs(mid: np.ndarray, ofi: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """untested2.flow3s.as1's per-candle inputs: log usable mid (finite, > 0, book_cov >= 0.5) and OFI where book_cov >= 0.5.
    Missing candles: mid / ofi NaN and cov 0 (load() fills book_cov nulls with 0)."""
    c = np.nan_to_num(np.asarray(cov, float), nan=0.0)
    m = np.asarray(mid, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lm = np.where(np.isfinite(m) & (m > 0) & (c >= 0.5), np.log(np.where(m > 0, m, 1.0)), np.nan)
    o = np.where(c >= 0.5, np.asarray(ofi, float), np.nan)
    return lm, o


class AS1Stream:
    """untested2.flow3s.as1 computed one UTC day at a time. Per symbol a carry of the previous 1,300 grid candles holds the
    trailing 1 h OFI window (1,200) and the last 100 candles whose 300 s markout needs the next day; each step scores the
    candles [carry - 100, end - 100) of carry + today, so every candle is scored once with exactly as1's window and
    markouts. Every tracked symbol must be stepped on every consecutive day (None arrays for a missing day) and flushed
    once after the last day. Output: per (symbol, hour) event counts and, per horizon, valid count, sum, sum of squares
    and a NaN flag (as1's polars mean propagates NaN within a symbol-hour)."""

    def __init__(self):
        self.carry: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.parts: list[dict[str, np.ndarray]] = []

    def step(self, sym: str, day_ms: int, lm_today: np.ndarray | None, ofi_today: np.ndarray | None, n: int = 28_800) -> int:
        K = K_CARRY
        c = self.carry.get(sym)
        clm, cof = c if c is not None else (np.full(K, np.nan), np.full(K, np.nan))
        if lm_today is None:
            lm_today, ofi_today = np.full(n, np.nan), np.full(n, np.nan)
        lm = np.concatenate([clm, lm_today])
        of = np.concatenate([cof, ofi_today])
        self.carry[sym] = (lm[-K:].copy(), of[-K:].copy())
        return self._score(sym, int(day_ms) - K * S3, lm, of, K - H_MAX, len(lm) - H_MAX)

    def flush(self, sym: str, next_day_ms: int) -> int:
        """Score the last 100 candles of the final day (their markouts past the window end are NaN, as in as1)."""
        c = self.carry.pop(sym, None)
        if c is None:
            return 0
        lm, of = c
        return self._score(sym, int(next_day_ms) - K_CARRY * S3, lm, of, K_CARRY - H_MAX, K_CARRY)

    def _score(self, sym: str, ms0: int, lm: np.ndarray, of: np.ndarray, lo: int, hi: int) -> int:
        mu, sd = roll_stats(of, W_OFI, WMIN_OFI)
        with np.errstate(all="ignore"):
            z = (of - mu) / sd
        ok = np.isfinite(z) & (np.abs(z) >= Z_OFI) & (sd > 0) & np.isfinite(lm) & (of != 0)
        ev = np.flatnonzero(ok[lo:hi]) + lo
        if len(ev) == 0:
            return 0
        sign = np.sign(of[ev])
        t = ms0 + S3 * ev.astype(np.int64)
        hour = t // H1
        uh, inv = np.unique(hour, return_inverse=True)
        rec = {"symbol": np.array([sym] * len(uh), dtype=object), "hour": uh, "n": np.bincount(inv, minlength=len(uh))}
        for h, k in AS_H.items():
            j = ev + k
            m = np.full(len(ev), np.nan)
            okj = j < len(lm)
            m[okj] = sign[okj] * 1e4 * (lm[j[okj]] - lm[ev[okj]])
            v = np.isfinite(m)
            mv = np.where(v, m, 0.0)
            rec[f"nv{h}"] = np.bincount(inv, weights=v.astype(float), minlength=len(uh))
            rec[f"s{h}"] = np.bincount(inv, weights=mv, minlength=len(uh))
            rec[f"ss{h}"] = np.bincount(inv, weights=mv * mv, minlength=len(uh))
            rec[f"nan{h}"] = np.bincount(inv, weights=(~v).astype(float), minlength=len(uh)) > 0
        self.parts.append(rec)
        return len(ev)

    def table(self):
        import polars as pl

        if not self.parts:
            return pl.DataFrame()
        cols = list(self.parts[0])
        d = {c: np.concatenate([p[c] for p in self.parts]) for c in cols}
        df = pl.DataFrame({c: (d[c].tolist() if c == "symbol" else d[c]) for c in cols})
        aggs = [pl.col("n").sum()]
        for h in AS_H:
            aggs += [pl.col(f"nv{h}").sum(), pl.col(f"s{h}").sum(), pl.col(f"ss{h}").sum(), pl.col(f"nan{h}").any()]
        return df.group_by(["symbol", "hour"]).agg(aggs).sort(["symbol", "hour"])


def parent_stat(H, part_b_ms: int = ms(PART_B)) -> dict:
    """H-AS1's registered statistic from a symbol-hour table: per symbol-hour mean (NaN if any event's markout is NaN, as
    as1's polars mean), pooled per hour over symbols (NaN propagates), Newey-West lag 2 per part; n_events per part."""
    import polars as pl

    from ai_trader.research.untested1.common import nw_t

    if H.height == 0:
        return {}
    cols = [pl.when(pl.col(f"nan{h}")).then(float("nan")).otherwise(pl.col(f"s{h}") / pl.col(f"nv{h}")).alias(f"m{h}") for h in AS_H]
    Hm = H.with_columns(cols).with_columns(pl.when(pl.col("hour") * H1 < part_b_ms).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part"))
    out = {}
    for part in ("A", "B", "all"):
        sub = Hm if part == "all" else Hm.filter(pl.col("part") == part)
        pooled = sub.group_by("hour").agg([pl.col(f"m{h}").mean() for h in AS_H]).sort("hour")
        res = {f"h{h}": nw_t(pooled[f"m{h}"].to_numpy(), 2) for h in AS_H}
        res["n_events"] = int(sub["n"].sum())
        out[part] = res
    return out


def symday(H, h: int = 30, part_b_ms: int = ms(PART_B)):
    """Symbol-day clusters of the event-level markout at horizon h: (part, symbol, day, sum, count)."""
    import polars as pl

    return (H.with_columns((pl.col("hour") * H1 // DAY).alias("day"))
            .group_by(["symbol", "day"]).agg(pl.col(f"s{h}").sum().alias("s"), pl.col(f"nv{h}").sum().alias("n"), pl.col("n").sum().alias("n_events"))
            .with_columns(pl.when(pl.col("day") * DAY < part_b_ms).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part"))
            .filter(pl.col("n") > 0).sort(["symbol", "day"]))


# ============================================================================ cross-venue spikes (unit-tested)
def trailing_med_mad(b: np.ndarray, w: int = XV_WIN, min_n: int = XV_MINWIN) -> tuple[np.ndarray, np.ndarray]:
    """Median and (raw, unscaled) median absolute deviation of the valid values in b[t-w .. t-1]; NaN with < min_n valid."""
    from numpy.lib.stride_tricks import sliding_window_view

    b = np.asarray(b, float)
    n = len(b)
    med = np.full(n, np.nan)
    mad = np.full(n, np.nan)
    if n <= w:
        return med, mad
    V = sliding_window_view(b, w)[: n - w]               # row r = b[r .. r + w - 1] -> trailing window of t = r + w
    cnt = np.isfinite(V).sum(axis=1)
    okr = cnt >= min_n
    if okr.any():
        Vo = V[okr]
        with np.errstate(all="ignore"):
            m = np.nanmedian(Vo, axis=1)
            d = np.nanmedian(np.abs(Vo - m[:, None]), axis=1)
        t = np.flatnonzero(okr) + w
        med[t] = m
        mad[t] = d
    return med, mad


def xv_events(t_ms: np.ndarray, b: np.ndarray, k: float = XV_K, floor_bp: float = XV_FLOOR_BP, sep: int = XV_SEP, hz: int = XV_HZ) -> list[dict]:
    """REP-RV4-XV7 spikes on a 1-minute grid of b (bp; NaN where a leg is not fresh): |b_t - med_t| >= k x MAD_t and >= floor
    (trailing 60-min median / MAD, >= 30 valid); events more than `sep` minutes apart (the last flag is updated at every
    accepted flag, as H-RV4); closure R = (b_t - b_{t+hz}) / (b_t - med_t), needs b_{t+hz} valid; clipped to [0, 1]."""
    b = np.asarray(b, float)
    med, mad = trailing_med_mad(b)
    exc = b - med
    with np.errstate(invalid="ignore"):
        flag = np.flatnonzero(np.isfinite(exc) & (np.abs(exc) >= k * mad) & (np.abs(exc) >= floor_bp))
    out, last, n = [], -10**9, len(b)
    for i in flag:
        if i - last <= sep:
            continue
        last = i
        j = i + hz
        if j >= n or not np.isfinite(b[j]):
            continue
        R = float((b[i] - b[j]) / exc[i])
        out.append({"ms": int(t_ms[i]), "exc_bp": float(exc[i]), "mad_bp": float(mad[i]), "R": R, "Rc": float(min(max(R, 0.0), 1.0))})
    return out


def rv4_events(t_ms: np.ndarray, bs: np.ndarray, w: int, wmin: int, sep: int, hz: int, zk: float = 3.0) -> list[dict]:
    """Port of untested2.flow3s.rv4's event loop on any clock (3 s: w 28,800, wmin 14,400, sep 1,200, hz 1,200)."""
    bs = np.asarray(bs, float)
    mu, sd = roll_stats(bs, w, wmin)
    with np.errstate(all="ignore"):
        z = (bs - mu) / sd
    flag = np.flatnonzero(np.isfinite(z) & (np.abs(z) >= zk) & (sd > 0))
    out, last, n = [], -10**9, len(bs)
    for i in flag:
        if i - last <= sep:
            continue
        last = i
        j = i + hz
        if j >= n or not np.isfinite(bs[j]):
            continue
        exc = bs[i] - mu[i]
        path = bs[i + 1:j + 1]
        with np.errstate(all="ignore"):
            best = np.nanmax((bs[i] - path) / exc) if np.isfinite(path).any() else np.nan
        out.append({"ms": int(t_ms[i]), "z": float(z[i]), "R": float((bs[i] - bs[j]) / exc), "R_best": float(best), "exc_bp": float(1e4 * exc)})
    return out


# ============================================================================ inference helpers (unit-tested)
def cluster_boot_means(sums, counts, reps: int = N_BOOT, seed: int = SEED, chunk: int = 250) -> np.ndarray:
    """Cluster bootstrap of a ratio mean: clusters resampled with replacement; draw = sum of drawn sums / drawn counts."""
    s = np.asarray(sums, float)
    n = np.asarray(counts, float)
    G = len(s)
    if G == 0 or n.sum() <= 0:
        return np.full(reps, np.nan)
    rng = np.random.default_rng(seed)
    out = []
    left = reps
    while left > 0:
        k = min(chunk, left)
        idx = rng.integers(0, G, size=(k, G))
        S = s[idx].sum(axis=1)
        N = n[idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(N > 0, S / np.maximum(N, 1e-300), np.nan))
        left -= k
    return np.concatenate(out)


def cr1_ratio(sums, counts) -> dict:
    """Ratio mean sum(s) / sum(n) with a one-way cluster-robust (CR1) SE, df G - 1 (OLS on a constant, cluster SEs)."""
    s = np.asarray(sums, float)
    n = np.asarray(counts, float)
    G = len(s)
    N = n.sum()
    if G == 0 or N <= 0:
        return {"G": G, "N": float(N), "mean": None, "se": None, "df": 0}
    m = float(s.sum() / N)
    e = s - m * n
    v = (e @ e) / N**2 * (G / max(G - 1, 1))
    return {"G": G, "N": float(N), "mean": m, "se": float(math.sqrt(v)), "df": G - 1}


def seg_test(sums, counts, h0: float, material: float, seed: int = SEED) -> dict:
    """One part: bootstrap p of mean > h0 ((1 + #draws <= h0) / (B + 1)) and of mean < material ((1 + #draws >= material) /
    (B + 1)), the 5th / 95th percentiles; CR1 analytic companions t(G - 1). pass = p_gt < 0.05 and mean >= material;
    contra = p_lt_mat < 0.05."""
    from scipy.stats import t as tdist

    c = cr1_ratio(sums, counts)
    if c["mean"] is None:
        return {"G": 0, "N": 0, "mean": None, "pass": False, "contra": False, "p_gt": None, "p_lt_mat": None}
    d = cluster_boot_means(sums, counts, seed=seed)
    d = d[np.isfinite(d)]
    m = c["mean"]
    p_gt = float((1 + np.sum(d <= h0)) / (1 + len(d)))
    p_lt = float((1 + np.sum(d >= material)) / (1 + len(d)))
    if c["se"] and c["se"] > 0:
        pa_gt = float(tdist.sf((m - h0) / c["se"], max(c["df"], 1)))
        pa_lt = float(tdist.cdf((m - material) / c["se"], max(c["df"], 1)))
    else:
        pa_gt, pa_lt = (0.0 if m > h0 else 1.0), (0.0 if m < material else 1.0)
    return {"G": c["G"], "N": c["N"], "mean": m, "se_cr1": c["se"], "boot_sd": float(np.std(d, ddof=1)) if len(d) > 1 else None,
            "lb95": float(np.percentile(d, 5)), "ub95": float(np.percentile(d, 95)), "h0": h0, "material": material,
            "p_gt": p_gt, "p_lt_mat": p_lt, "p_gt_analytic": pa_gt, "p_lt_mat_analytic": pa_lt,
            "pass": bool(p_gt < 0.05 and m >= material), "contra": bool(p_lt < 0.05)}


def overall(parts: dict) -> tuple[str, dict]:
    """Supports iff both parts pass; contradicts iff either part contradicts; else inconclusive."""
    seg = {k: ("supports" if v.get("pass") else "contradicts" if v.get("contra") else "inconclusive") for k, v in parts.items()}
    if all(v == "supports" for v in seg.values()):
        return "supports", seg
    if any(v == "contradicts" for v in seg.values()):
        return "contradicts", seg
    return "inconclusive", seg


def spearman_trait(a, b, rho_min: float, reps: int = N_BOOT, seed: int = SEED, groups=None) -> dict:
    """Trait persistence across pairs / coins: Spearman of part-A and part-B values; permutation p (part-B ranks permuted;
    floor 1 / (B + 1)); Fisher z companion SE 1 / sqrt(n - 3), its one-sided p of rho < rho_min and its 90 % band.
    pass = p_perm < 0.05 and rho >= rho_min; contra = Fisher p(rho < rho_min) < 0.05. `groups` (e.g. venue) adds a
    descriptive within-group partial Spearman (ranks residualised on group dummies)."""
    from scipy.stats import norm, rankdata

    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    if n < 5:
        return {"n": n, "rho": None, "pass": False, "contra": False, "p_perm": None}
    ra, rb = rankdata(a), rankdata(b)
    ea, eb = (ra - ra.mean()) / ra.std(), (rb - rb.mean()) / rb.std()
    rho = float(np.mean(ea * eb))
    rng = np.random.default_rng(seed)
    perm = np.array([float(np.mean(ea * eb[rng.permutation(n)])) for _ in range(reps)])
    p_perm = float((1 + np.sum(perm >= rho)) / (1 + reps))
    se = 1.0 / math.sqrt(max(n - 3, 1))
    zr = math.atanh(max(min(rho, 0.999999), -0.999999))
    out = {"n": n, "rho": rho, "p_perm": p_perm, "p_fisher": float(norm.sf(zr / se)),
           "p_lt_rho_min_fisher": float(norm.cdf((zr - math.atanh(rho_min)) / se)),
           "fisher_lo90": math.tanh(zr - 1.6448536269514722 * se), "fisher_hi90": math.tanh(zr + 1.6448536269514722 * se),
           "rho_min": rho_min, "pass": bool(p_perm < 0.05 and rho >= rho_min)}
    out["contra"] = bool(out["p_lt_rho_min_fisher"] < 0.05)
    if groups is not None:
        g = np.asarray(groups)
        keys = sorted(set(g.tolist()))
        Z = np.column_stack([np.ones(n)] + [(g == k).astype(float) for k in keys[1:]])
        res_a = ra - Z @ np.linalg.lstsq(Z, ra, rcond=None)[0]
        res_b = rb - Z @ np.linalg.lstsq(Z, rb, rcond=None)[0]
        out["within_group_partial"] = float(np.corrcoef(res_a, res_b)[0, 1]) if res_a.std() > 1e-12 and res_b.std() > 1e-12 else None
    return out


def holm(p: dict) -> dict:
    from ai_trader.research.v1ccost.common import holm as _h

    return _h(p)


def sidak(p, n: int):
    from ai_trader.research.v1ccost.common import sidak as _s

    return _s(p, n)


def power_one_sided(effect: float, se: float, h0: float = 0.0, alpha: float = 0.05) -> float:
    from scipy.stats import norm

    if not se or se <= 0:
        return float("nan")
    return float(norm.sf(norm.isf(alpha) - (effect - h0) / se))


# ============================================================================ origin's registry (record() patch) and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("MICROREP",)) -> dict:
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
