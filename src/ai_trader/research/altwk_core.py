"""ALTWK core: windows, per-symbol 15m KPIs, the cost model and the strategy pick rules (shared by study and shadow scanner).

Definitions are the registered ones (research/hypotheses_pending/ALTWK.yaml). Everything here is trailing-only: a value at
bar index i uses bars <= i (bar i is known at its close, ts_open + 15 min).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

NY = ZoneInfo("America/New_York")
M15 = 900_000
H1 = 3_600_000
DAY = 86_400_000
BARS_D = 96
BARS_7D = 672
CUTOFF_MS = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
EXCLUDE_ALT = {"BTCUSDT", "ETHUSDT", "ETHBTCUSDT", "SPYUSDT"}   # ETHBTC is a ratio contract, not an alt

# registered thresholds
NEW_D, OLD_D = 90.0, 365.0
MIN_AGE_D = 2.0
MIN_TURN_DESC = 300_000.0
MIN_TURN_STRAT = 1_000_000.0
MIN_NZ = 0.9
Q_USD = 300.0
TAKER = 5.5e-4
SLIP = 2.0e-4
HS_HAIRCUT = 1.5
SURGE_MIN = math.log(3.0)
HOLD_BARS = 16
MAX_POS = 5


# ------------------------------------------------------------------ windows


@dataclass(frozen=True)
class Window:
    wid: str          # Friday (W) or Tuesday (V) date
    kind: str         # "W" weekend, "V" weekday control
    s_ms: int
    e_ms: int

    @property
    def segment(self) -> str:
        return "clean_holdout" if self.s_ms >= CUTOFF_MS else "llm_in_sample"


def _ny_ms(d: date, hh: int = 20) -> int:
    return int(datetime.combine(d, time(hh, 0), tzinfo=NY).timestamp() * 1000)


def windows(first: date, last: date, kind: str = "W") -> list[Window]:
    """W: Fri 20:00 ET -> Sun 20:00 ET; V: Tue 20:00 ET -> Thu 20:00 ET; start dates in [first, last]."""
    wd = 4 if kind == "W" else 1
    d = first + timedelta(days=(wd - first.weekday()) % 7)
    out = []
    while d <= last:
        out.append(Window(d.isoformat(), kind, _ny_ms(d), _ny_ms(d + timedelta(days=2))))
        d += timedelta(days=7)
    return out


def current_or_next_weekend(now_ms: int) -> Window:
    d = datetime.fromtimestamp(now_ms / 1000, NY).date()
    for w in windows(d - timedelta(days=7), d + timedelta(days=7), "W"):
        if now_ms < w.e_ms:
            return w
    raise RuntimeError("no weekend window")


# ------------------------------------------------------------------ per-symbol KPIs


def regrid(k: pl.DataFrame, step: int = M15) -> pl.DataFrame:
    """Full 15m grid between the first and last bar: missing bars get close carried, OHLC = close, turnover 0."""
    if k.height == 0:
        return k
    k = k.sort("ts").unique("ts", keep="last")
    grid = pl.DataFrame({"ts": np.arange(int(k["ts"][0]), int(k["ts"][-1]) + 1, step, dtype=np.int64)})
    g = grid.join(k, on="ts", how="left")
    g = g.with_columns(pl.col("close").forward_fill())
    return g.with_columns([pl.col(c).fill_null(pl.col("close")) for c in ("open", "high", "low")]
                          + [pl.col("turnover").fill_null(0.0), pl.col("volume").fill_null(0.0)])


def _rsum(x: np.ndarray, n: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(1, len(x) + 1)
    return cs[i] - cs[np.maximum(i - n, 0)]


def features(k: pl.DataFrame, launch_ms: int, funding: pl.DataFrame | None = None, oi: pl.DataFrame | None = None,
             scale: int = 1) -> pl.DataFrame:
    """Per-bar trailing KPIs for one symbol (k already regridded). Column close_ms = ts + bar (the time the row is known).

    scale = bars per 15 minutes (1 for 15m bars, 3 for the 5m sensitivity): every window keeps its clock length."""
    BD, B7, B4 = BARS_D * scale, BARS_7D * scale, 16 * scale
    ts = k["ts"].to_numpy()
    c = k["close"].to_numpy().astype(np.float64)
    h = k["high"].to_numpy().astype(np.float64)
    lo = k["low"].to_numpy().astype(np.float64)
    tv = k["turnover"].to_numpy().astype(np.float64)
    n = len(c)
    lc = np.log(np.maximum(c, 1e-300))
    r = np.r_[np.nan, np.diff(lc)]
    idx = np.arange(n)
    turn24 = _rsum(tv, BD)
    t16 = _rsum(tv, B4)
    prior_n = np.minimum(np.maximum(idx + 1 - B4, 0), B7)
    prior_sum = _rsum(tv, B4 + B7) - t16
    with np.errstate(divide="ignore", invalid="ignore"):
        surge = np.where((prior_n >= 2 * BD) & (prior_sum > 0) & (t16 > 0), np.log(t16 / (prior_sum / np.maximum(prior_n, 1) * B4)), np.nan)
    nz96 = _rsum((tv > 0).astype(np.float64), BD) / np.minimum(idx + 1, BD)
    s = pl.DataFrame({"r": r, "lc": lc, "h": h, "lo": lo, "c": c, "tv": tv})
    s = s.with_columns(
        sigma15=pl.col("r").rolling_std(B7, min_samples=2 * BD),
        ema16=pl.col("lc").ewm_mean(span=B4, adjust=False),
        ema96=pl.col("lc").ewm_mean(span=BD, adjust=False),
        hi96p=pl.col("h").rolling_max(BD).shift(1),
        lo96p=pl.col("lo").rolling_min(BD).shift(1),
        cmax7=pl.col("c").rolling_max(B7, min_samples=BD),
        r24=pl.col("lc") - pl.col("lc").shift(BD),
        r1h=pl.col("lc") - pl.col("lc").shift(4 * scale),
        ami=pl.when(pl.col("tv") > 0).then(pl.col("r").abs() / pl.col("tv") * 1e6).otherwise(None),
    ).with_columns(
        max1h24=pl.col("r1h").rolling_max(BD, min_samples=BD // 2),
        amihud=pl.col("ami").rolling_mean(BD, min_samples=BD // 4).log(),
    )
    sig = s["sigma15"].to_numpy()
    sig_d = sig * math.sqrt(BD)
    with np.errstate(divide="ignore", invalid="ignore"):
        trend = (s["ema16"].to_numpy() - s["ema96"].to_numpy()) / sig_d
    hi96p, lo96p = s["hi96p"].to_numpy(), s["lo96p"].to_numpy()
    brk = np.where(c > hi96p, 1, np.where(c < lo96p, -1, 0)).astype(np.int8)
    close_ms = ts + M15 // scale
    out = pl.DataFrame({
        "close_ms": close_ms, "close": c, "high": h, "low": lo, "turnover": tv, "age_d": (close_ms - launch_ms) / DAY,
        "turn24": turn24, "surge": surge, "nz96": nz96, "sigma15": sig, "sigma_d": sig_d, "trend": trend, "brk": brk,
        "dd7": lc - np.log(s["cmax7"].to_numpy()), "r24": s["r24"].to_numpy(), "max1h24": s["max1h24"].to_numpy(),
        "amihud": s["amihud"].to_numpy(),
    })
    if funding is not None and funding.height:
        f = funding.sort("ts").select(pl.col("ts").alias("f_ms"), pl.col("rate").alias("fund"))
        out = out.join_asof(f, left_on="close_ms", right_on="f_ms", strategy="backward").drop("f_ms")
    else:
        out = out.with_columns(fund=pl.lit(None, dtype=pl.Float64))
    if oi is not None and oi.height:
        o = oi.sort("ts").select((pl.col("ts") + 4 * H1).alias("o_ms"), pl.col("oi"))
        out = out.join_asof(o, left_on="close_ms", right_on="o_ms", strategy="backward").drop("o_ms")
        o2 = o.rename({"o_ms": "o2_ms", "oi": "oi_24"})
        out = (out.with_columns((pl.col("close_ms") - DAY).alias("m24")).join_asof(o2, left_on="m24", right_on="o2_ms", strategy="backward")
               .with_columns(doi=(pl.col("oi") / pl.col("oi_24")).log()).drop(["m24", "o2_ms", "oi_24"]))
    else:
        out = out.with_columns(oi=pl.lit(None, dtype=pl.Float64), doi=pl.lit(None, dtype=pl.Float64))
    return out.fill_nan(None)


def eligible(df: pl.DataFrame, min_turn: float) -> pl.Expr:
    return (pl.col("age_d") >= MIN_AGE_D) & (pl.col("turn24") >= min_turn) & (pl.col("nz96") >= MIN_NZ) & pl.col("sigma15").is_not_null()


# ------------------------------------------------------------------ outcomes inside a window


def window_outcome(f: pl.DataFrame, w: Window, scale: int = 1) -> dict | None:
    """Token-window outcomes from the per-bar frame (bars with close in (s, e]); scale as in features()."""
    cm = f["close_ms"].to_numpy()
    i0 = np.searchsorted(cm, w.s_ms)
    if i0 >= len(cm) or cm[i0] != w.s_ms:
        return None
    i1 = np.searchsorted(cm, w.e_ms, side="right") - 1
    if i1 - i0 < 150 * scale:
        return None
    c = f["close"].to_numpy()[i0:i1 + 1]
    hi = f["high"].to_numpy()[i0 + 1:i1 + 1]
    lo = f["low"].to_numpy()[i0 + 1:i1 + 1]
    lc = np.log(c)
    r = np.diff(lc)
    s2 = float(np.sum(r * r))
    rsk = float(math.sqrt(len(r)) * np.sum(r ** 3) / s2 ** 1.5) if s2 > 0 else np.nan
    rku = float(len(r) * np.sum(r ** 4) / s2 ** 2) if s2 > 0 else np.nan
    r1 = lc[::4 * scale]
    r1 = np.diff(r1)
    r4 = np.diff(lc[::16 * scale])
    s1 = float(np.sum(r1 * r1))
    vr = float(np.sum(r4 * r4) / s1) if s1 > 0 else np.nan
    sig_w = float(f["sigma15"][int(i0)] or np.nan) * math.sqrt(192 * scale)
    mfe = float(np.log(np.max(hi) / c[0]))
    mae = float(np.log(np.min(lo) / c[0]))
    return {"n_bars": int(len(r)), "rW": float(lc[-1] - lc[0]), "rsk": rsk, "rku": rku, "vr": vr, "mfe": mfe, "mae": mae,
            "sig_w": sig_w, "expl_up": float(mfe >= 3 * sig_w), "expl_dn": float(mae <= -3 * sig_w),
            "expl_up_raw": float(mfe >= 0.20), "expl_dn_raw": float(mae <= -0.20), "full": bool(cm[i1] == w.e_ms)}


# ------------------------------------------------------------------ costs


@dataclass(frozen=True)
class CostModel:
    a: float          # log(spread_bp) = a + b log(turn24)
    b: float
    mult: float = 1.0

    def half_spread(self, turn24: np.ndarray) -> np.ndarray:
        sp_bp = np.exp(self.a + self.b * np.log(np.maximum(turn24, 1.0)))
        return np.clip(HS_HAIRCUT * sp_bp / 2.0, 0.5, 300.0) * 1e-4

    def per_side(self, turn24: np.ndarray, sigma_d: np.ndarray, q: float = Q_USD) -> np.ndarray:
        imp = np.nan_to_num(sigma_d, nan=0.05) * np.sqrt(q / np.maximum(turn24, 1.0))
        return self.mult * (TAKER + SLIP + self.half_spread(turn24) + imp)


def fit_cost_model(tickers: list[dict], crypto: set[str]) -> CostModel:
    x, y = [], []
    for t in tickers:
        s = t["symbol"]
        if s not in crypto:
            continue
        b, a, tv = float(t.get("bid1Price") or 0), float(t.get("ask1Price") or 0), float(t.get("turnover24h") or 0)
        if b <= 0 or a <= b or tv < 5e4:
            continue
        x.append(math.log(tv))
        y.append(math.log((a - b) / ((a + b) / 2) * 1e4))
    X = np.c_[np.ones(len(x)), np.array(x)]
    coef = np.linalg.lstsq(X, np.array(y), rcond=None)[0]
    return CostModel(float(coef[0]), float(coef[1]))


# ------------------------------------------------------------------ cross-sectional helpers and pick rules


def rank_gauss(x: np.ndarray) -> np.ndarray:
    """Van der Waerden score within a cross-section (NaN stays NaN)."""
    from scipy.stats import norm, rankdata

    out = np.full(len(x), np.nan)
    m = np.isfinite(x)
    if m.sum() >= 2:
        out[m] = norm.ppf(rankdata(x[m]) / (m.sum() + 1))
    return out


def s1_candidates(snap: pl.DataFrame, new_only: bool = False) -> pl.DataFrame:
    """S1/S2 trigger at one bar close: surge >= log 3, upside breakout, trend > 0; strategy eligibility; ranked by surge."""
    q = snap.filter(eligible(snap, MIN_TURN_STRAT) & (pl.col("surge") >= SURGE_MIN) & (pl.col("brk") == 1) & (pl.col("trend") > 0))
    if new_only:
        q = q.filter(pl.col("age_d") < NEW_D)
    return q.sort("surge", descending=True)


def s3_picks(snap: pl.DataFrame, k: int = 5) -> pl.DataFrame:
    return snap.filter(eligible(snap, MIN_TURN_STRAT) & pl.col("max1h24").is_not_null()).sort("max1h24", descending=True).head(k)


def s4_picks(snap: pl.DataFrame, k: int = 3) -> tuple[list[str], list[str]]:
    q = snap.filter(eligible(snap, MIN_TURN_STRAT) & pl.col("surge").is_not_null() & pl.col("trend").is_not_null())
    if q.height < 2 * k:
        return [], []
    sc = rank_gauss(q["surge"].to_numpy()) + rank_gauss(q["trend"].to_numpy())
    q = q.with_columns(score=pl.Series(sc)).sort("score", descending=True)
    syms = q["symbol"].to_list()
    return syms[:k], syms[-k:]
