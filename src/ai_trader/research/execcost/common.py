"""EXECCOST shared pieces (IDEATION-11 2026-12-29k programme 3, charter v3): constants, guarded writes, the multi-horizon
port of H-AS1's frozen event rule, the port of COSTAUD's pegged-entry simulation with a posting delay, the estimators
and the captured appends to the shared files.

Ids: D-EXECCOST-0 (premise outputs), MEC-AS1-PEGFILL (primary), MEC-AS1-DECAY, MEC-AS1-1M, MON-AS1-DELAY.

Measurement only. Inputs are read-only: flow_3s and flow_1m through Lake.read_asof one UTC day partition at a time
(untested2.flow3s.DayPart / microrep.flow readers), UNTESTED-2's 3 s cache data/research/untested2/f3 (RB-1 only),
COSTAUD's 3 s cache data/research/costaud/c3 and measurement files data/research/costaud/meas/full (peg, taker),
MICROREP's symbol-hour AS1 tables and tiers (data/research/microrep). Derived data go to data/research/execcost/
(guarded). Nothing is downloaded or deleted. config/, crates/, the lake, the archive, the engine, the executor, desk loops
and the pinned functions (untested2.flow3s.as1 / roll_stats, repl.as1f, costaud.measure.peg_rows) are imported at most,
never edited.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "execcost"
CAP = OUT / "append"
MR = ROOT / "data" / "research" / "microrep"
CA = ROOT / "data" / "research" / "costaud"
VERSION = "execcost.v1"
PROGRAMME = "EXECCOST"
SEED = 20261230
N_BOOT = 2000
S3 = 3_000
H1 = 3_600_000
DAY = 86_400_000
MIN = 60_000

AS_OF = datetime(2026, 12, 29, 22, 0, tzinfo=UTC)          # fixed lake read time (data cut)
CUT = datetime(2026, 7, 1, tzinfo=UTC)                     # research.knowledge_cutoff (every sample is after it)
START = datetime(2026, 11, 7, tzinfo=UTC)                  # H-AS1's window and COSTAUD's DAY0 (grid index 0)
END = datetime(2026, 12, 29, tzinfo=UTC)
PART_B = datetime(2026, 12, 3, tzinfo=UTC)                 # H-AS1's split: Part A < 2026-12-03 <= Part B
PILOT_DAY = datetime(2026, 12, 29, tzinfo=UTC)             # outside the window: pilot standard errors only
PILOT_END = datetime(2026, 12, 29, 21, 0, tzinfo=UTC)      # pilot events / decisions before this (30 min of markouts < AS_OF)

# ---- H-AS1's frozen event rule (untested2.flow3s.as1)
W_OFI, WMIN_OFI, Z_OFI = 1200, 600, 2.0
AS_H = {3: 1, 30: 10, 60: 20, 300: 100}                    # H-AS1's horizons (s -> candles)
DECAY_H = {3: 1, 30: 10, 60: 20, 120: 40, 300: 100, 600: 200, 1800: 600}
H_MAX_RB = 100
H_MAX_RUN = 600

# ---- MEC-AS1-PEGFILL / MON-AS1-DELAY (IDEATION-11 sections 6 / 20)
ADV_WIN = 10                                               # fill candle f is adverse iff an event e in [f - 10, f] runs against the side
MARK_C = {30: 10, 60: 20, 300: 100}                        # post-fill markout horizons (candles); 60 s registered
H0_PEG, MAT_PEG = -0.1, -0.3                               # bp (H0: D >= -0.1; H1: D <= -0.3)
DELAY_C = 10                                               # 30 s wait
PEG_W = 300                                                # COSTAUD / live_small window (15 min)
MAT_DELAY = 0.3                                            # bp saving on affected decisions
TIER_NAMES = ("liquid", "mid", "illiquid")

# ---- MEC-AS1-DECAY (section 18)
DECAY_PEAK_MAX_S = 120
H0_DECAY, MAT_DECAY = 0.75, 0.5
PEAK_FLOOR_BP = 0.05

# ---- MEC-AS1-1M (section 15)
W1M, WMIN1M = 60, 30                                       # the same trailing 1 h rule on 1-minute candles
RHO_MIN, RHO_MAT = 0.4, 0.6
RATIO_IN = (0.5, 1.5)
RATIO_OUT = (1 / 3, 3.0)
MIN_EV3 = 200                                              # gate per symbol-day (fixed in the premise from counts)
MIN_EV1 = 20

FAMILY = {"D-EXECCOST-0": "OTHER", "MEC-AS1-PEGFILL": "adverse_selection", "MEC-AS1-DECAY": "adverse_selection",
          "MEC-AS1-1M": "adverse_selection", "MON-AS1-DELAY": "execution"}
PRIMARY = "MEC-AS1-PEGFILL"
SECONDARIES = ("MEC-AS1-DECAY", "MEC-AS1-1M", "MON-AS1-DELAY")


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


DAY0_MS = ms(START)


def part_of_ms(t_ms) -> np.ndarray:
    return np.where(np.asarray(t_ms, np.int64) < ms(PART_B), "A", "B")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/execcost" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/execcost/)")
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
        raise SystemExit("EXECCOST: premise.json missing (run the premise step D-EXECCOST-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    for k in keys:
        if not pr.get(k):
            raise SystemExit(f"EXECCOST: premise check {k} did not pass (RB-1)")
    return pr


# ============================================================================ H-AS1 multi-horizon port (unit-tested)
def roll_stats(x: np.ndarray, w: int, min_n: int):
    from ai_trader.research.untested2.flow3s import roll_stats as _rs   # H-AS1's frozen helper

    return _rs(x, w, min_n)


def as1_inputs(mid, ofi, cov):
    from ai_trader.research.microrep.common import as1_inputs as _ai     # MICROREP's port of as1's per-candle inputs

    return _ai(mid, ofi, cov)


def events(lm: np.ndarray, of: np.ndarray, w: int = W_OFI, wmin: int = WMIN_OFI) -> tuple[np.ndarray, np.ndarray]:
    """H-AS1's frozen event rule on one contiguous grid: candle t is an event iff OFI_t != 0, the mid is usable and
    |OFI_t - mean| / sd >= 2 over the trailing w candles (>= wmin valid, sd > 0). Returns (event mask, sign of OFI)."""
    mu, sd = roll_stats(of, w, wmin)
    with np.errstate(all="ignore"):
        z = (of - mu) / sd
    ok = np.isfinite(z) & (np.abs(z) >= Z_OFI) & (sd > 0) & np.isfinite(lm) & (of != 0)
    return ok, np.sign(np.where(ok, of, 0.0))


class EXStream:
    """H-AS1's events and markouts one UTC day at a time on the 3 s grid, every candle scored once (as microrep.AS1Stream,
    whose carry is 1,200 + 100): the carry is 1,200 trailing candles + h_max markout candles, and each step scores
    [carry - h_max, end - h_max) of carry + today. Per (symbol, hour): n events; per horizon h in `own`: valid count, sum,
    sum of squares and a NaN flag over the events valid at h (AS1Stream's columns); if `common`: the count and the
    per-horizon sums / sums of squares over the events valid at every horizon of `common`. Events of the symbols in
    `keep` are also kept as (grid index from START, sign)."""

    def __init__(self, own: dict[int, int] = AS_H, common: dict[int, int] | None = None, h_max: int = H_MAX_RB, keep=()):
        self.own, self.common, self.h_max = dict(own), (dict(common) if common else None), int(h_max)
        need = max(list(self.own.values()) + (list(self.common.values()) if self.common else []))
        if need > self.h_max:
            raise ValueError("h_max below the longest horizon")
        self.K = W_OFI + self.h_max
        self.keep = set(keep)
        self.carry: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.parts: list[dict[str, np.ndarray]] = []
        self.ev: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    def step(self, sym: str, day_ms: int, lm_today, ofi_today, n: int = 28_800) -> int:
        K = self.K
        c = self.carry.get(sym)
        clm, cof = c if c is not None else (np.full(K, np.nan), np.full(K, np.nan))
        if lm_today is None:
            lm_today, ofi_today = np.full(n, np.nan), np.full(n, np.nan)
        lm = np.concatenate([clm, lm_today])
        of = np.concatenate([cof, ofi_today])
        self.carry[sym] = (lm[-K:].copy(), of[-K:].copy())
        return self._score(sym, int(day_ms) - K * S3, lm, of, K - self.h_max, len(lm) - self.h_max)

    def flush(self, sym: str, next_day_ms: int) -> int:
        c = self.carry.pop(sym, None)
        if c is None:
            return 0
        lm, of = c
        return self._score(sym, int(next_day_ms) - self.K * S3, lm, of, self.K - self.h_max, self.K)

    def _score(self, sym, ms0, lm, of, lo, hi) -> int:
        ok, sg = events(lm, of)
        ev = np.flatnonzero(ok[lo:hi]) + lo
        if len(ev) == 0:
            return 0
        sign = sg[ev]
        t = ms0 + S3 * ev.astype(np.int64)
        if sym in self.keep:
            self.ev.setdefault(sym, []).append((((t - DAY0_MS) // S3).astype(np.int32), sign.astype(np.int8)))
        hour = t // H1
        uh, inv = np.unique(hour, return_inverse=True)
        rec = {"symbol": np.array([sym] * len(uh), dtype=object), "hour": uh, "n": np.bincount(inv, minlength=len(uh))}

        def mk(k):
            j = ev + k
            m = np.full(len(ev), np.nan)
            okj = j < len(lm)
            m[okj] = sign[okj] * 1e4 * (lm[j[okj]] - lm[ev[okj]])
            return m

        cache = {}
        for h, k in self.own.items():
            m = cache.setdefault(k, mk(k))
            v = np.isfinite(m)
            mv = np.where(v, m, 0.0)
            rec[f"nv{h}"] = np.bincount(inv, weights=v.astype(float), minlength=len(uh))
            rec[f"s{h}"] = np.bincount(inv, weights=mv, minlength=len(uh))
            rec[f"ss{h}"] = np.bincount(inv, weights=mv * mv, minlength=len(uh))
            rec[f"nan{h}"] = np.bincount(inv, weights=(~v).astype(float), minlength=len(uh)) > 0
        if self.common:
            M = {h: cache.setdefault(k, mk(k)) for h, k in self.common.items()}
            allv = np.logical_and.reduce([np.isfinite(m) for m in M.values()])
            rec["nc"] = np.bincount(inv, weights=allv.astype(float), minlength=len(uh))
            for h, m in M.items():
                mv = np.where(allv, m, 0.0)
                rec[f"sc{h}"] = np.bincount(inv, weights=mv, minlength=len(uh))
                rec[f"ssc{h}"] = np.bincount(inv, weights=mv * mv, minlength=len(uh))
        self.parts.append(rec)
        return len(ev)

    def table(self):
        import polars as pl

        if not self.parts:
            return pl.DataFrame()
        cols = list(self.parts[0])
        d = {c: np.concatenate([p[c] for p in self.parts]) for c in cols}
        df = pl.DataFrame({c: (d[c].tolist() if c == "symbol" else d[c]) for c in cols})
        aggs = [pl.col(c).any() if c.startswith("nan") else pl.col(c).sum() for c in cols if c not in ("symbol", "hour")]
        return df.group_by(["symbol", "hour"]).agg(aggs).sort(["symbol", "hour"])

    def events_of(self, sym: str) -> tuple[np.ndarray, np.ndarray]:
        L = self.ev.get(sym) or []
        if not L:
            return np.zeros(0, np.int64), np.zeros(0, np.int8)
        g = np.concatenate([a for a, _ in L]).astype(np.int64)
        s = np.concatenate([b for _, b in L])
        o = np.argsort(g, kind="stable")
        return g[o], s[o]


def run_stream(st: EXStream, source, syms_of_day, day_list, end_day: datetime, on_day=None) -> EXStream:
    """microrep.flow.run_as1's loop with any EXStream: every symbol seen is stepped on every later day (NaN when absent)
    and flushed after the last day."""
    tracked: set[str] = set()
    for day in day_list:
        seen = set()
        want = set(syms_of_day(day))
        for sym, a in source(day):
            if sym not in want:
                continue
            lm, of = as1_inputs(a["mid"], a["ofi"], a["cov"])
            st.step(sym, ms(day), lm, of)
            seen.add(sym)
            if on_day is not None:
                on_day(day, sym, a)
        for sym in tracked - seen:
            st.step(sym, ms(day), None, None)
        tracked |= seen
        log("stream day", day.date(), "symbols", len(seen), "tracked", len(tracked))
    for sym in sorted(tracked):
        st.flush(sym, ms(end_day))
    return st


class DayPart1m:
    """untested2.flow3s.DayPart for flow_1m: Lake.read_asof over one hive day directory."""

    def __init__(self, lake, day: datetime, category: str):
        self._lake = lake
        self._dir = lake.root / "flow_1m" / "venue=bybit" / f"category={category}" / f"date={day.date().isoformat()}"

    def __getattr__(self, name):
        return getattr(self._lake, name)

    def exists(self) -> bool:
        return self._dir.is_dir() and any(self._dir.glob("*.parquet"))

    def _glob(self, table: str) -> str:
        assert table == "flow_1m", table
        return self._dir.as_posix() + "/*.parquet"

    def read_asof(self, table, as_of, **kw):
        from ai_trader.storage.lake import Lake

        return Lake.read_asof(self, table, as_of, **kw)


# ============================================================================ event windows (unit-tested)
def count_in(g: np.ndarray, lo, hi) -> np.ndarray:
    """Number of sorted indices g inside [lo, hi] (inclusive), vectorised over lo / hi."""
    return np.searchsorted(g, np.asarray(hi), "right") - np.searchsorted(g, np.asarray(lo), "left")


def annotate(ev_g: np.ndarray, ev_s: np.ndarray, i: np.ndarray, side: np.ndarray, f: np.ndarray, win: int = ADV_WIN) -> dict:
    """Per peg row (decision candle i, side, fill candle f or -1): dec_adv / dec_sup = an event at candle i whose OFI sign is
    -side / +side; fill_adv / fill_sup = an event in [f - win, f] against / with the side; fill_adv_strict = in
    [f - win, f - 1]. Sides: +1 buy peg resting on the bid (adverse = selling flow, OFI < 0), -1 sell peg."""
    gp, gn = ev_g[ev_s > 0], ev_g[ev_s < 0]
    i, side, f = np.asarray(i, np.int64), np.asarray(side), np.asarray(f, np.int64)
    pos_i, neg_i = count_in(gp, i, i) > 0, count_in(gn, i, i) > 0
    filled = f >= 0
    fl, fh = np.where(filled, f - win, -10), np.where(filled, f, -10)
    pos_f, neg_f = count_in(gp, fl, fh) > 0, count_in(gn, fl, fh) > 0
    pos_s, neg_s = count_in(gp, fl, fh - 1) > 0, count_in(gn, fl, fh - 1) > 0
    buy = side > 0
    return {"dec_adv": np.where(buy, neg_i, pos_i), "dec_sup": np.where(buy, pos_i, neg_i),
            "fill_adv": filled & np.where(buy, neg_f, pos_f), "fill_sup": filled & np.where(buy, pos_f, neg_f),
            "fill_adv_strict": filled & np.where(buy, neg_s, pos_s)}


# ============================================================================ COSTAUD peg port with a posting delay (unit-tested)
def peg_sim(a: dict, dec: np.ndarray, tick: np.ndarray, q: np.ndarray, fee_gap: float, skip: int = 0, W: int = PEG_W,
            marks: dict[int, int] | None = None):
    """costaud.measure.peg_rows (execv1c f3_repeg semantics) with two knobs: fills before window candle `skip` are not
    allowed (the order is posted `skip` candles late, at the touch at the close of candle i + skip, and keeps re-pegging),
    and the window holds W candles (the chase is at the next usable of candles i + W + 1 .. i + W + 3). The decision set
    (i + 303 < n, >= 80 % of the first 300 window candles present, tick > 0) and every cost stay measured from the
    decision candle's mid. skip = 0, W = 300 equals peg_rows. Returns a dict of arrays per side (+1 then -1, stacked):
    i, side, filled, w, cov, slip_fill, chase, cost, lim, f (fill candle or -1) and mark<h> for h in `marks`."""
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud.measure import fill_state

    n = len(a["mid"])
    ok = dec + PEG_W + 3 < n
    dec, tick, q = dec[ok], tick[ok], q[ok]
    I0 = dec[:, None] + 1 + np.arange(PEG_W)[None, :]
    cov = a["present"][I0].mean(axis=1)
    keep = (cov >= 0.8) & np.isfinite(tick) & (tick > 0)
    dec, tick, q, cov = dec[keep], tick[keep], q[keep], cov[keep]
    I = dec[:, None] + 1 + np.arange(W)[None, :]
    inb = I < n
    Ic = np.minimum(I, n - 1)
    out = {k: [] for k in ("i", "side", "filled", "w", "cov", "slip_fill", "chase", "cost", "lim", "f")}
    for h in (marks or {}):
        out[f"mark{h}"] = []
    for side in (1, -1):
        prev = Ic - 1
        b, s_ = CC.touch_arrays(a["mid"][prev], a["spread_bps"][prev], tick[:, None])
        lim = b if side > 0 else s_
        pu = a["usable"][prev] & inb
        x = a["low"][Ic] if side > 0 else a["high"][Ic]
        eps = tick[:, None] * 1e-6
        with np.errstate(invalid="ignore"):
            hit = pu & np.isfinite(x) & ((x < lim - eps) if side > 0 else (x > lim + eps))
        if skip:
            hit[:, :skip] = False
        filled = hit.any(axis=1)
        w = np.where(filled, hit.argmax(axis=1), -1)
        m0 = a["mid"][dec]
        lim_f = np.where(filled, lim[np.arange(len(dec)), np.maximum(w, 0)], np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            slip_f = side * 1e4 * np.log(lim_f / m0)
        fs = fill_state(a, dec + W + 1)
        fc = np.maximum(fs, 0)
        dep = a["da25"][fc] if side > 0 else a["db25"][fc]
        chase = CC.taker_slip(m0, a["mid"][fc], a["spread_bps"][fc], CC.walk_bp(1.0, dep) * q, side)
        chase = np.where(fs >= 0, chase, np.nan)
        f = np.where(filled, dec + 1 + np.maximum(w, 0), -1)
        out["i"].append(dec)
        out["side"].append(np.full(len(dec), side, np.int8))
        out["filled"].append(filled)
        out["w"].append(w.astype(np.int32))
        out["cov"].append(cov.astype(np.float32))
        out["slip_fill"].append(slip_f)
        out["chase"].append(chase)
        out["cost"].append(np.where(filled, slip_f, chase + fee_gap))
        out["lim"].append(lim_f)
        out["f"].append(f)
        for h, k in (marks or {}).items():
            jf = np.where(filled, f + k, 0)
            mk_ok = filled & (jf < n)
            jfc = np.minimum(jf, n - 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[f"mark{h}"].append(np.where(mk_ok & a["usable"][jfc], side * 1e4 * np.log(a["mid"][jfc] / lim_f), np.nan))
    return {k: np.concatenate(v) for k, v in out.items()}


# ============================================================================ estimators (unit-tested)
def cluster_boot_means(sums, counts, reps: int = N_BOOT, seed: int = SEED):
    from ai_trader.research.microrep.common import cluster_boot_means as _cb

    return _cb(sums, counts, reps=reps, seed=seed)


def cr1_ratio(sums, counts) -> dict:
    from ai_trader.research.microrep.common import cr1_ratio as _cr

    return _cr(sums, counts)


def within_parts(y, adv, g):
    """Symbol-day fixed-effect difference: per cluster g with both groups, d_g = mean(y | adv) - mean(y | other) and
    h_g = n_a n_o / (n_a + n_o); D = sum h_g d_g / sum h_g, which equals OLS of y on the indicator with cluster fixed
    effects, and whose cluster score is h_g (d_g - D). Returns (s_g = h_g d_g, h_g, n_a, n_o) per usable cluster."""
    import polars as pl

    d = pl.DataFrame({"y": np.asarray(y, float), "a": np.asarray(adv, bool), "g": np.asarray(g)}).filter(pl.col("y").is_finite())
    agg = d.group_by("g").agg(pl.col("y").filter(pl.col("a")).sum().alias("sa"), pl.col("a").sum().alias("na"),
                              pl.col("y").filter(~pl.col("a")).sum().alias("so"), (~pl.col("a")).sum().alias("no"))
    agg = agg.filter((pl.col("na") > 0) & (pl.col("no") > 0)).sort("g")
    na, no = agg["na"].to_numpy().astype(float), agg["no"].to_numpy().astype(float)
    dg = agg["sa"].to_numpy() / na - agg["so"].to_numpy() / no
    h = na * no / (na + no)
    return h * dg, h, na, no


def test_lower(sums, counts, h0: float, material: float, seed: int = SEED) -> dict:
    """Ratio estimator sum(s) / sum(n) with symbol-day clusters, claim direction DOWN (H1: mean <= material < h0):
    bootstrap p of 'mean >= h0' = (1 + #draws >= h0) / (B + 1) and of 'mean <= material' = (1 + #draws <= material) /
    (B + 1); 5th / 95th percentiles; CR1 analytic companions t(G - 1). pass = p_ge_h0 < 0.05 and mean <= material;
    contra = p_le_mat < 0.05."""
    from scipy.stats import t as tdist

    c = cr1_ratio(sums, counts)
    if c["mean"] is None or c["G"] < 2:
        return {"G": c["G"], "mean": c["mean"], "pass": False, "contra": False, "p_ge_h0": None, "p_le_mat": None}
    d = cluster_boot_means(sums, counts, seed=seed)
    d = d[np.isfinite(d)]
    m = c["mean"]
    p1 = float((1 + np.sum(d >= h0)) / (1 + len(d)))
    p2 = float((1 + np.sum(d <= material)) / (1 + len(d)))
    se, df = c["se"], max(c["df"], 1)
    pa1 = float(tdist.sf((h0 - m) / se, df)) if se else (0.0 if m < h0 else 1.0)
    pa2 = float(tdist.sf((m - material) / se, df)) if se else (0.0 if m > material else 1.0)
    return {"G": c["G"], "N": c["N"], "mean": m, "se_cr1": se, "boot_sd": float(np.std(d, ddof=1)),
            "lb95": float(np.percentile(d, 5)), "ub95": float(np.percentile(d, 95)), "h0": h0, "material": material,
            "p_ge_h0": p1, "p_le_mat": p2, "p_ge_h0_analytic": pa1, "p_le_mat_analytic": pa2,
            "pass": bool(p1 < 0.05 and m <= material), "contra": bool(p2 < 0.05)}


def test_upper(sums, counts, h0: float, material: float, seed: int = SEED) -> dict:
    """The same with the claim direction UP (H1: mean >= material > h0): p of 'mean <= h0' and of 'mean >= material'."""
    from scipy.stats import t as tdist

    c = cr1_ratio(sums, counts)
    if c["mean"] is None or c["G"] < 2:
        return {"G": c["G"], "mean": c["mean"], "pass": False, "contra": False, "p_le_h0": None, "p_ge_mat": None}
    d = cluster_boot_means(sums, counts, seed=seed)
    d = d[np.isfinite(d)]
    m = c["mean"]
    p1 = float((1 + np.sum(d <= h0)) / (1 + len(d)))
    p2 = float((1 + np.sum(d >= material)) / (1 + len(d)))
    se, df = c["se"], max(c["df"], 1)
    pa1 = float(tdist.sf((m - h0) / se, df)) if se else (0.0 if m > h0 else 1.0)
    pa2 = float(tdist.sf((material - m) / se, df)) if se else (0.0 if m < material else 1.0)
    return {"G": c["G"], "N": c["N"], "mean": m, "se_cr1": se, "boot_sd": float(np.std(d, ddof=1)),
            "lb95": float(np.percentile(d, 5)), "ub95": float(np.percentile(d, 95)), "h0": h0, "material": material,
            "p_le_h0": p1, "p_ge_mat": p2, "p_le_h0_analytic": pa1, "p_ge_mat_analytic": pa2,
            "pass": bool(p1 < 0.05 and m >= material), "contra": bool(p2 < 0.05)}


def decay_ratio(S: np.ndarray, n: np.ndarray, hs: list[int]) -> tuple[float, int, np.ndarray]:
    """M(h) = sum_g S[g, h] / sum_g n[g]; peak = max_h M(h); R = M(1800) / M(peak) (+inf when the peak <= PEAK_FLOOR_BP)."""
    N = float(np.sum(n))
    if N <= 0:
        return float("nan"), -1, np.full(len(hs), np.nan)
    M = S.sum(axis=0) / N
    j = int(np.argmax(M))
    R = float(M[-1] / M[j]) if M[j] > PEAK_FLOOR_BP else float("inf")
    return R, hs[j], M


def decay_test(S: np.ndarray, n: np.ndarray, hs: list[int], reps: int = N_BOOT, seed: int = SEED) -> dict:
    """MEC-AS1-DECAY per part. S[g, h] = per symbol-day sums of the common-sample markouts (hs ascending, last 1,800 s),
    n[g] = common-sample events. Bootstrap: clusters resampled, R recomputed with the draw's own peak; p of 'R >= 0.75' =
    (1 + #draws >= 0.75) / (B + 1), p of 'R <= 0.5' likewise. Analytic: delta method for M(1800) / M(h*) at the point's
    peak horizon with CR1 cluster scores, t(G - 1). pass = peak horizon <= 120 s, R <= 0.5 and p_ge_h0 < 0.05;
    contra = p_le_mat < 0.05."""
    from scipy.stats import t as tdist

    S, n = np.asarray(S, float), np.asarray(n, float)
    G = len(n)
    R, hpk, M = decay_ratio(S, n, hs)
    if G < 2 or not np.isfinite(M).all():
        return {"G": G, "R": R, "pass": False, "contra": False, "p_ge_h0": None, "p_le_mat": None}
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    for b in range(reps):
        k = rng.integers(0, G, size=G)
        draws[b] = decay_ratio(S[k], n[k], hs)[0]
    p1 = float((1 + np.sum(draws >= H0_DECAY)) / (1 + reps))
    p2 = float((1 + np.sum(draws <= MAT_DECAY)) / (1 + reps))
    N = n.sum()
    j = hs.index(hpk)
    psi_l = (S[:, -1] - M[-1] * n) / N
    psi_p = (S[:, j] - M[j] * n) / N
    f = G / max(G - 1, 1)
    vl, vp, cv = f * psi_l @ psi_l, f * psi_p @ psi_p, f * psi_l @ psi_p
    se = math.sqrt(max(vl + R * R * vp - 2 * R * cv, 0.0)) / abs(M[j]) if np.isfinite(R) and M[j] != 0 else None
    pa1 = float(tdist.sf((H0_DECAY - R) / se, G - 1)) if se else None
    pa2 = float(tdist.sf((R - MAT_DECAY) / se, G - 1)) if se else None
    fin = draws[np.isfinite(draws)]
    return {"G": G, "N": float(N), "R": R, "peak_h": hpk, "M": {str(h): float(m) for h, m in zip(hs, M, strict=True)},
            "se_delta": se, "lb95": float(np.percentile(draws, 5)), "ub95": float(np.percentile(draws, 95)),
            "share_inf_draws": float(np.mean(~np.isfinite(draws))), "boot_sd_finite": float(np.std(fin, ddof=1)) if len(fin) > 1 else None,
            "p_ge_h0": p1, "p_le_mat": p2, "p_ge_h0_analytic": pa1, "p_le_mat_analytic": pa2,
            "pass": bool(hpk <= DECAY_PEAK_MAX_S and np.isfinite(R) and R <= MAT_DECAY and p1 < 0.05), "contra": bool(p2 < 0.05)}


def spearman(a, b) -> float:
    from scipy.stats import rankdata

    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5:
        return float("nan")
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def onem_test(day, m3, m1, s3, n3, s1, n1, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """MEC-AS1-1M per part over gated symbol-days: rho = Spearman(m3, m1); day bootstrap (days resampled with all their
    symbol-days) for rho; level ratio L = (sum s1 / sum n1) / (sum s3 / sum n3) with a symbol-day cluster bootstrap.
    pass = rho >= 0.6, rho's 5th percentile > 0.4 and L inside [0.5, 1.5]; contra = p(rho >= 0.4) < 0.05 or L's 90 % band
    entirely outside [1/3, 3]. Analytic companion: Fisher z of rho with SE 1.06 / sqrt(n - 3) (liberal: ignores day
    clustering); delta-method CR1 band of L."""
    from scipy.stats import norm

    day = np.asarray(day)
    m3, m1 = np.asarray(m3, float), np.asarray(m1, float)
    s3, n3, s1, n1 = (np.asarray(x, float) for x in (s3, n3, s1, n1))
    n = len(m3)
    rho = spearman(m3, m1)
    if n < 10 or not np.isfinite(rho):
        return {"n": n, "rho": rho, "pass": False, "contra": False, "p_le_rho_min": None}
    rng = np.random.default_rng(seed)
    ud = np.unique(day)
    idx = {d: np.flatnonzero(day == d) for d in ud}
    rd = np.empty(reps)
    Ld = np.empty(reps)
    G = n
    for b in range(reps):
        pick = np.concatenate([idx[d] for d in rng.choice(ud, size=len(ud), replace=True)])
        rd[b] = spearman(m3[pick], m1[pick])
        k = rng.integers(0, G, size=G)
        Ld[b] = (s1[k].sum() / n1[k].sum()) / (s3[k].sum() / n3[k].sum())
    rd = rd[np.isfinite(rd)]
    L = (s1.sum() / n1.sum()) / (s3.sum() / n3.sum())
    p_le = float((1 + np.sum(rd <= RHO_MIN)) / (1 + len(rd)))
    p_ge = float((1 + np.sum(rd >= RHO_MIN)) / (1 + len(rd)))
    lo, hi = float(np.percentile(rd, 5)), float(np.percentile(rd, 95))
    Llo, Lhi = float(np.nanpercentile(Ld, 5)), float(np.nanpercentile(Ld, 95))
    se_z = 1.06 / math.sqrt(max(n - 3, 1))
    zr = math.atanh(max(min(rho, 0.999999), -0.999999))
    pa = float(norm.sf((zr - math.atanh(RHO_MIN)) / se_z))
    # delta method for L with symbol-day scores
    M3, M1 = s3.sum() / n3.sum(), s1.sum() / n1.sum()
    p3 = (s3 - M3 * n3) / n3.sum()
    p1_ = (s1 - M1 * n1) / n1.sum()
    f = G / max(G - 1, 1)
    gl = np.array([1 / M3, -M1 / M3**2]) if M3 != 0 else np.array([np.nan, np.nan])
    V = f * np.array([[p1_ @ p1_, p1_ @ p3], [p1_ @ p3, p3 @ p3]])
    seL = float(math.sqrt(max(gl @ V @ gl, 0.0))) if np.isfinite(gl).all() else None
    outside = (Lhi < RATIO_OUT[0]) or (Llo > RATIO_OUT[1])
    return {"n": n, "days": len(ud), "rho": rho, "rho_lb95": lo, "rho_ub95": hi, "p_le_rho_min": p_le, "p_ge_rho_min": p_ge,
            "p_le_rho_min_analytic_fisher": pa, "L": float(L), "L_lb95": Llo, "L_ub95": Lhi, "L_se_delta": seL,
            "mean3": float(M3), "mean1": float(M1),
            "pass": bool(rho >= RHO_MAT and lo > RHO_MIN and RATIO_IN[0] <= L <= RATIO_IN[1]),
            "contra": bool(p_ge < 0.05 or outside)}


def overall(parts: dict) -> tuple[str, dict]:
    """Supports iff both parts pass; contradicts iff either part contradicts; else inconclusive."""
    seg = {k: ("supports" if v.get("pass") else "contradicts" if v.get("contra") else "inconclusive") for k, v in parts.items()}
    if all(v == "supports" for v in seg.values()):
        return "supports", seg
    if any(v == "contradicts" for v in seg.values()):
        return "contradicts", seg
    return "inconclusive", seg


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
    return float(norm.sf(norm.isf(alpha) - abs(effect - h0) / se))


# ============================================================================ origin's registry (record() patch) and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("EXECCOST",)) -> dict:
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
