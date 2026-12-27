"""PAYSCAN common: segments, interval / persistence statistics, point-in-time regimes, cash rate, the row summary and the
pre-declared D-PAY-R screen. Pure functions except the cached regime / cash builders.

Definitions follow block PAYSCAN (research/hypotheses_pending/PAYSCAN.yaml):
  interval   two-sided 80 % Newey-West (Bartlett) interval of the mean margin per period; lag = max(lag_min,
             ceil(3 x half-life of the series in steps)) capped at 120; panels are averaged per period first.
  persistence AR(1) phi with intercept, half-life ln 0.5 / ln phi (inf if phi >= 1, 0 if phi <= 0).
  regimes    (a) BTCUSDT v0 cell (causal 4h labeller) at the latest 4h close <= t; (b) BTC 30-day RV tercile vs its
             trailing-365-day terciles (values strictly before, >= 180 days); (c) L-universe mean 7-day funding sum tercile
             (same rule; funding settled strictly before 01:00 of the day).
  screen     S1 IS lower 80 % NW bound > 0 (after cash for C-cash / L); S2 HO point > 0 with a minimum HO n; S3 persistence
             (C: half-life >= break-even hold; L: by construction; E: >= 2/3 of IS years with >= 10 obs positive).
             Regime sub-rows: S1 with the two-sided 1 - 0.2 / 6 interval (lower 1.67 % point).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.core.config import load

ROOT = load().root
OUT = ROOT / "data" / "research" / "payscan"
H = 3_600_000
DAY = 86_400_000
EPOCH = date(1970, 1, 1)
CUT = date(2026, 7, 1)
CUT_D = (CUT - EPOCH).days
Z80 = 1.2815515655446004            # two-sided 80 %: lower 10 % point
ZB6 = 2.1280452788897             # two-sided 1 - 0.2 / 6: lower 1.667 % point (Bonferroni over six sub-rows)
ZB6_ALT = 1.8339146358159142      # the registration's parenthetical "lower 3.33 % point" (reported as a sensitivity)
LAG_CAP = 120
MIN_HO = {"day": 60, "trade": 10, "event": 10, "week": 10}
VOL_NAMES = ("vol_low", "vol_mid", "vol_high")
FUND_NAMES = ("fund_low", "fund_normal", "fund_crowded")

# config/risk.yaml (Bybit linear VIP0) and CARRYX spot / futures conventions
PERP_TAKER = (5.5 + 2.0) / 1e4        # per market leg incl. slippage
PERP_MAKER = (2.0 + 1.3) / 1e4        # maker + peg slip
SPOT_FEE = 10e-4
SPOT_TIERS = ((50e6, 1e-4), (5e6, 3e-4), (0.0, 8e-4))


def day_of(d: date) -> int:
    return (d - EPOCH).days


def date_of(di: int) -> date:
    return EPOCH + timedelta(days=int(di))


def seg_of_day(di) -> np.ndarray:
    return np.where(np.asarray(di) < CUT_D, "IS", "HO")


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


# ====================================================================== statistics
def nw_se(x: np.ndarray, lag: int) -> float:
    """Newey-West (Bartlett) standard error of the mean."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(math.sqrt(max(v, 0.0) / n))


def cluster_se(x: np.ndarray, groups: np.ndarray) -> float:
    """Cluster-robust standard error of the mean (one-way clustering)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, g = x[ok], np.asarray(groups)[ok]
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    _, inv = np.unique(g, return_inverse=True)
    s = np.bincount(inv, weights=e)
    G = len(s)
    adj = G / (G - 1) if G > 1 else 1.0
    return float(math.sqrt(adj * (s @ s)) / n)


def ar1(x: np.ndarray) -> dict:
    """AR(1) with intercept on consecutive finite pairs: phi and half-life in steps."""
    x = np.asarray(x, float)
    a, b = x[:-1], x[1:]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return {"phi": float("nan"), "half_life": float("nan"), "n": int(ok.sum())}
    a, b = a[ok], b[ok]
    va = np.var(a)
    phi = float(np.cov(a, b, bias=True)[0, 1] / va) if va > 0 else float("nan")
    return {"phi": phi, "half_life": half_life(phi), "n": int(ok.sum())}


def half_life(phi: float) -> float:
    if not np.isfinite(phi):
        return float("nan")
    if phi >= 1:
        return float("inf")
    if phi <= 0:
        return 0.0
    return float(math.log(0.5) / math.log(phi))


def lag_for(hl: float, lag_min: int) -> int:
    if not np.isfinite(hl):
        return LAG_CAP if hl == float("inf") else lag_min
    return int(min(LAG_CAP, max(lag_min, math.ceil(3 * hl))))


def mean_run(flag: np.ndarray) -> float:
    """Mean length of runs of True."""
    f = np.asarray(flag, bool)
    if not f.any():
        return 0.0
    d = np.diff(np.r_[0, f.astype(int), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return float(np.mean(ends - starts))


def interval(x: np.ndarray, lag: int, z: float = Z80, groups: np.ndarray | None = None) -> dict:
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return {"n": int(ok.sum()), "mean": float(np.nanmean(x)) if ok.any() else float("nan"), "se": float("nan"), "lo": float("nan"), "hi": float("nan"), "t": float("nan")}
    m = float(x[ok].mean())
    se = cluster_se(x, groups) if groups is not None else nw_se(x[ok], lag)
    return {"n": int(ok.sum()), "mean": m, "se": se, "lo": m - z * se, "hi": m + z * se, "t": m / se if se > 0 else float("nan")}


def sharpe_like(x: np.ndarray, ppy: float) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3 or x.std() == 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1) * math.sqrt(ppy))


# ====================================================================== regimes and cash (point in time, cached)
REG_PATH = OUT / "regimes.npz"


def trailing_tercile(x: np.ndarray, win: int = 365, min_n: int = 180) -> np.ndarray:
    """0 / 1 / 2 by x_t vs the 1/3 and 2/3 quantiles of the finite values in [t - win, t); -1 before min_n."""
    out_ = np.full(len(x), -1, np.int8)
    for t in range(len(x)):
        w = x[max(0, t - win): t]
        w = w[np.isfinite(w)]
        if len(w) < min_n or not np.isfinite(x[t]):
            continue
        q1, q2 = np.quantile(w, [1 / 3, 2 / 3])
        out_[t] = 0 if x[t] < q1 else (2 if x[t] > q2 else 1)
    return out_


def build_regimes() -> dict:
    """Daily (row d = state known at 01:00 UTC of day d) vol tercile and funding regime, and the BTC 4h v0 cells."""
    from ai_trader.research import regimes
    from ai_trader.research.carryx import xs as X
    from ai_trader.research.frame import market_frame

    dl = X.panel("L")
    days = dl.days
    k = dl.syms.index("BTCUSDT")
    c = dl.C[:, k]
    r = np.r_[np.nan, np.diff(np.log(c))]                   # r[d] = ln(C_d / C_d-1), known at 01:00 d
    rv = np.full(len(c), np.nan)
    for t in range(30, len(c)):
        w = r[t - 29: t + 1]
        if np.isfinite(w).sum() >= 25:
            rv[t] = np.nanstd(w, ddof=1) * math.sqrt(365)
    F = dl.F.copy()                                           # F[d] = settlements in (01:00 d, 01:00 d+1] -> known at d+1
    F[F == 0] = np.nan
    known = np.vstack([np.full((1, F.shape[1]), np.nan), F[:-1]])   # row d: settled in (01:00 d-1, 01:00 d]
    f7 = np.full(F.shape, np.nan)
    for t in range(7, len(days)):
        w = known[t - 6: t + 1]
        okc = np.isfinite(w).sum(0) >= 5
        f7[t, okc] = np.nansum(w[:, okc], 0)
    fmkt = np.array([np.nanmean(row) if np.isfinite(row).any() else np.nan for row in f7])
    vol = trailing_tercile(rv)
    fund = trailing_tercile(fmkt)
    f = market_frame("BTCUSDT", "4h", datetime(2026, 12, 27, 0, tzinfo=UTC), funding=False, oi=False, start=datetime(2020, 3, 25, tzinfo=UTC))
    lab = regimes.label(f, bar_hours=4.0)
    cts = lab["close_ts"].cast(pl.Datetime("ms", "UTC")).dt.epoch("ms").to_numpy().astype(np.int64)
    cell = np.array([int(x[1:]) if x else 0 for x in lab["cell"].to_list()], np.int8)
    out("x")
    np.savez_compressed(REG_PATH, days=days, vol=vol, fund=fund, rv=rv, fmkt=fmkt, cts=cts, cell=cell)
    return load_regimes()


def load_regimes() -> dict:
    if not REG_PATH.exists():
        return build_regimes()
    z = np.load(REG_PATH)
    return {k: z[k] for k in z.files}


def regime_at(reg: dict, ms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vol, fund, v0) for observation times ms: day state of the latest 01:00 UTC <= t, v0 at the latest 4h close <= t."""
    ms = np.asarray(ms, np.int64)
    di = (ms - H) // DAY
    j = di - int(reg["days"][0])
    ok = (j >= 0) & (j < len(reg["days"]))
    jj = np.clip(j, 0, len(reg["days"]) - 1)
    vol = np.where(ok, reg["vol"][jj], -1).astype(np.int8)
    fund = np.where(ok, reg["fund"][jj], -1).astype(np.int8)
    k = np.searchsorted(reg["cts"], ms, side="right") - 1
    v0 = np.where(k >= 0, reg["cell"][np.maximum(k, 0)], 0).astype(np.int8)
    return vol, fund, v0


_TB: dict[int, float] | None = None


def tbill_day(di: np.ndarray) -> np.ndarray:
    """TB3MS / 100 of the previous calendar month for each day index (carryx.basis.tbill; flat-extended at the ends)."""
    global _TB
    if _TB is None:
        p = OUT / "tbill.json"
        if p.exists():
            _TB = {int(k): v for k, v in json.loads(p.read_text()).items()}
        else:
            from ai_trader.research.carryx import basis as B
            _TB = B.tbill()
            out("tbill.json").write_text(json.dumps({str(k): v for k, v in _TB.items()}))
    ks = np.array(sorted(_TB))
    vs = np.array([_TB[k] for k in ks])
    i = np.clip(np.searchsorted(ks, np.asarray(di), side="right") - 1, 0, len(ks) - 1)
    return vs[i]


# ====================================================================== rows
@dataclass
class Row:
    id: str
    label: str
    klass: str                       # C | C-cash | L | E
    unit: str                        # what one period's numbers mean
    kind: str                        # day | trade | event | week (for the minimum HO n)
    ppy: float                       # observations per year (per-unit-risk annualisation)
    ann: float | None                # multiply a per-period mean (per unit notional) by this for %/yr of notional
    capital: float                   # capital per unit notional
    lag_min: int
    obs: pl.DataFrame                # day, gross, cost, margin, cash, vol, fund, v0 (+ group)
    rate: np.ndarray                 # payment-rate series for persistence (natural step)
    rate_step: str
    screened: bool = True
    rt_cost: float = float("nan")    # round-trip cost (C rows: break-even hold)
    hold_days: float = float("nan")  # reference holding period (days)
    extra: dict = field(default_factory=dict)
    risk_override: dict | None = None
    group_col: str | None = None


def _screen_var(row: Row, o: pl.DataFrame) -> np.ndarray:
    m = o["margin"].to_numpy().astype(float)
    if row.klass in ("C-cash", "L"):
        m = m - o["cash"].to_numpy().astype(float)
    return m


def _seg_stats(row: Row, o: pl.DataFrame, z: float = Z80, lag: int | None = None) -> dict:
    if o.height == 0:
        return {"n": 0}
    x = _screen_var(row, o)
    g = o[row.group_col].to_numpy() if row.group_col else None
    if lag is None:
        lag = lag_for(ar1(x)["half_life"], row.lag_min)
    iv = interval(x, lag, z, g)
    ivm = interval(o["margin"].to_numpy().astype(float), lag, z, g)
    gross = o["gross"].to_numpy().astype(float)
    cost = o["cost"].to_numpy().astype(float)
    res = {"n": o.height, "lag": lag, "gross": float(np.nanmean(gross)), "cost": float(np.nanmean(cost)),
           "margin": ivm["mean"], "margin_lo": ivm["lo"], "margin_hi": ivm["hi"], "margin_t": ivm["t"],
           "screen_mean": iv["mean"], "screen_lo": iv["lo"], "screen_hi": iv["hi"], "screen_t": iv["t"],
           "cash": float(np.nanmean(o["cash"].to_numpy())),
           "risk_gross": sharpe_like(gross, row.ppy), "risk_margin": sharpe_like(o["margin"].to_numpy(), row.ppy),
           "first_day": str(date_of(int(o["day"].min()))), "last_day": str(date_of(int(o["day"].max())))}
    if row.ann is not None:
        res["gross_ann_pct_notional"] = res["gross"] * row.ann * 100
        res["cost_ann_pct_notional"] = res["cost"] * row.ann * 100
        res["margin_ann_pct_capital"] = res["margin"] * row.ann * 100 / row.capital
        res["screen_ann_pct_capital"] = res["screen_mean"] * row.ann * 100 / row.capital
        res["screen_lo_ann_pct_capital"] = res["screen_lo"] * row.ann * 100 / row.capital
    return res


def _years(row: Row, o: pl.DataFrame) -> dict:
    x = _screen_var(row, o)
    yrs = np.array([date_of(int(d)).year for d in o["day"].to_numpy()])
    return {str(y): {"n": int((yrs == y).sum()), "mean": float(np.nanmean(x[yrs == y]))} for y in sorted(set(yrs.tolist()))}


def _regime_table(o: pl.DataFrame, col: str, names) -> dict:
    out_ = {}
    for lv in sorted(set(o[col].to_list())):
        s = o.filter(pl.col(col) == lv)
        nm = names[lv] if names is not None and 0 <= lv < len(names) else (f"R{lv}" if col == "v0" and lv > 0 else "na")
        out_[nm] = {"n": s.height, "gross": float(s["gross"].mean()), "margin": float(s["margin"].mean()),
                    "screen_mean": float((s["margin"] - s["cash"]).mean())}
    return out_


def _s3(row: Row, o_is: pl.DataFrame, hl_rate: float, be_hold: float) -> tuple[bool, str]:
    if row.klass == "L":
        return True, "contractual convergence"
    if row.klass in ("C", "C-cash"):
        ok = bool(np.isfinite(hl_rate) and np.isfinite(be_hold) and hl_rate >= be_hold and be_hold > 0)
        return ok, f"half-life {hl_rate:.1f} vs break-even {be_hold:.1f} ({row.rate_step} steps / days)"
    yrs = _years(row, o_is)
    ev = [v["mean"] for v in yrs.values() if v["n"] >= 10]
    pos = sum(1 for m in ev if m > 0)
    ok = len(ev) > 0 and pos >= math.ceil(2 * len(ev) / 3)
    return ok, f"{pos}/{len(ev)} IS years positive"


def screen(row: Row, o_is: pl.DataFrame, o_ho: pl.DataFrame, hl_rate: float, be_hold: float, z: float = Z80, lag_is=None, lag_ho=None) -> dict:
    if o_is.height == 0:
        return {"status": "UNSCREENABLE", "S1": None, "S2": None, "S3": None, "why": "no IS data"}
    a = _seg_stats(row, o_is, z, lag_is)
    s1 = bool(np.isfinite(a["screen_lo"]) and a["screen_lo"] > 0)
    min_ho = MIN_HO[row.kind]
    if o_ho.height < min_ho:
        s2 = None
    else:
        s2 = bool(float(np.nanmean(_screen_var(row, o_ho))) > 0)
    s3, why3 = _s3(row, o_is, hl_rate, be_hold)
    if s2 is None:
        status = "WATCH" if s1 else "FAILS"
    else:
        status = "CLEARS" if (s1 and s2 and s3) else "FAILS"
    failed = [k for k, v in (("S1", s1), ("S2", s2), ("S3", s3)) if v is False] + (["HO-THIN"] if s2 is None else [])
    return {"status": status, "S1": s1, "S2": s2, "S3": s3, "S3_detail": why3, "failed": failed, "is_lo": a["screen_lo"],
            "is_mean": a["screen_mean"], "ho_n": o_ho.height, "ho_mean": float(np.nanmean(_screen_var(row, o_ho))) if o_ho.height else None}


def summarize(row: Row) -> dict:
    o = row.obs.with_columns(pl.Series("seg", seg_of_day(row.obs["day"].to_numpy())))
    o_is, o_ho = o.filter(pl.col("seg") == "IS"), o.filter(pl.col("seg") == "HO")
    per = ar1(row.rate)
    gross_day = None
    be_hold = float("nan")
    if row.klass in ("C", "C-cash") and o_is.height:
        gross_day = float(np.nanmean(o_is["gross"].to_numpy()))       # C rows are daily
        be_hold = row.rt_cost / gross_day if gross_day > 0 else float("inf")
    flag = (o["gross"] > o["cost"]).to_numpy()
    res = {"id": row.id, "label": row.label, "class": row.klass, "unit": row.unit, "kind": row.kind, "capital_per_notional": row.capital,
           "screened": row.screened, "rt_cost": row.rt_cost, "hold_days": row.hold_days,
           "IS": _seg_stats(row, o_is), "HO": _seg_stats(row, o_ho),
           "persistence": {"rate_step": row.rate_step, "phi": per["phi"], "half_life_steps": per["half_life"], "n": per["n"],
                           "breakeven_hold_days": be_hold, "mean_run_gross_gt_cost": mean_run(flag)},
           "years": _years(row, o), "regimes": {"IS": {}, "HO": {}}, "extra": row.extra}
    for sg, oo in (("IS", o_is), ("HO", o_ho)):
        if oo.height:
            res["regimes"][sg] = {"vol": _regime_table(oo, "vol", VOL_NAMES), "fund": _regime_table(oo, "fund", FUND_NAMES),
                                  "v0": _regime_table(oo, "v0", None)}
    if row.risk_override:
        for sg, v in row.risk_override.items():
            if res[sg].get("n"):
                res[sg]["risk_margin"] = v
    if row.screened:
        res["screen"] = screen(row, o_is, o_ho, per["half_life"], be_hold)
        subs = {}
        for col, names in (("vol", VOL_NAMES), ("fund", FUND_NAMES)):
            for lv, nm in enumerate(names):
                si, sh = o_is.filter(pl.col(col) == lv), o_ho.filter(pl.col(col) == lv)
                sc = screen(row, si, sh, per["half_life"], be_hold, ZB6) if si.height >= 10 else {"status": "TOO-FEW", "n_is": si.height}
                if si.height >= 10:
                    sc["n_is"] = si.height
                    sc["S1_at_3.33pct"] = bool(_seg_stats(row, si, ZB6_ALT)["screen_lo"] > 0)
                subs[nm] = sc
        res["subrows"] = subs
    return res


def jdump(o, path: Path) -> None:
    def conv(x):
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, np.bool_):
            return bool(x)
        if isinstance(x, (date, datetime)):
            return str(x)
        raise TypeError(type(x))
    path.write_text(json.dumps(o, indent=1, default=conv, allow_nan=True))
