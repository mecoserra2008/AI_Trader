"""CARRYX cross-sectional funding carry, perp only (H-CARRYX-1..5, research/hypotheses_pending/CARRYX_r1.yaml).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 2500 --slots light --threads 1 \
        --name carryx_xs -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.carryx.xs build   # daily panels (cached)
    ... -m ai_trader.research.carryx.xs run --seg is      # llm_in_sample statistics only
    ... -m ai_trader.research.carryx.xs run --seg ho      # adds the clean_holdout (read once, after the IS record)

Daily book (decision at the 00:00 UTC settlement, filled at the 01:00 close, held to the next day's 01:00 close):
  signal  s_i(d) = mean annualised funding (rate x 8760 / interval_h) over settlements in (00:00 d - W, 00:00 d], >= 3 prints;
  rank    among the names eligible at d (listed >= 30 days, fresh 01:00 bar, trailing 30-day median daily turnover >= MIN_TURN,
          finite signal, >= MIN_NAMES eligible); percentile rank p in (0, 1];
  legs    long: enter at p <= q, stay while p <= min(2q, 0.5); short: enter at p >= 1 - q, stay while p >= 1 - min(2q, 0.5);
  weights equal within a leg; leg totals L + S = 1 with L beta_L = S beta_S (beta-neutral to BTC; beta = 0.5 x 60-day OLS
          beta on daily returns + 0.5, clipped [0.2, 3]; known at d);
  P&L     price = sum w_i (C_i(d+1) / C_i(d) - 1) (simple returns: dollar P&L per unit gross notional), funding = - sum w_i x
          sum of the rates settled in (01:00 d, 01:00 d+1], costs = sum |w_i - w_i drifted| x c_i, c_i = taker 5.5 bp +
          tier half-spread / slip (2 / 6 / 16 bp by 30-day median turnover >= 100 M / 20 M / else); maker variant 3.3 bp.
A delisted name's last return runs to its last traded close. Universes: L = the 23 lake majors (CARRY universe), lake
as_of 2026-12-25; W = the ALTWK raw universe (778 Bybit USDT perps incl. 265 delisted, 15m klines + funding, 2024-12-01 ..
2026-12-18).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.carry.data import DAY_MS, H_MS, ROOT, UNIVERSE

XOUT = ROOT / "data" / "research" / "carryx"
ALTWK = ROOT / "data" / "research" / "altwk" / "raw"
AS_OF_L = datetime(2026, 12, 25, tzinfo=UTC)
CUT = date(2026, 7, 1)
EPOCH = date(1970, 1, 1)
CUT_D = (CUT - EPOCH).days
TAKER, MAKER = 5.5e-4, 3.3e-4
TIERS = ((100e6, 2e-4), (20e6, 6e-4), (0.0, 16e-4))
MIN_TURN = {"L": 5e6, "W": 5e6}
MIN_NAMES = 10
LIST_D = 30
NW_LAG = 7
GRID_Q = (0.1, 0.2, 1 / 3)
GRID_W = (3, 7, 21)
PRIMARY = (0.2, 7)
FIRST_DAY = {"L": date(2021, 1, 1), "W": date(2025, 1, 1)}
LAST_DAY = {"L": date(2026, 12, 23), "W": date(2026, 12, 17)}   # last P&L day (needs the next day's 01:00 close)


# ====================================================================== daily panel


@dataclass
class Daily:
    syms: list[str]
    days: np.ndarray        # day index (UTC days since epoch); row d = decision at 00:00 d
    C: np.ndarray           # (D, K) close at 01:00 of day d (last traded close at or before; NaN before listing)
    fresh: np.ndarray       # (D, K) bool: a real bar closed within the hour before 01:00 d
    turn: np.ndarray        # (D, K) turnover of UTC day d (USD)
    F: np.ndarray           # (D, K) sum of rates settled in (01:00 d, 01:00 d+1]
    first: np.ndarray       # (K,) first bar day
    fund: dict              # sym -> (ts ms, rate)

    def save(self, path) -> None:
        np.savez_compressed(path, syms=np.array(self.syms), days=self.days, C=self.C, fresh=self.fresh, turn=self.turn, F=self.F, first=self.first)
        with open(str(path) + ".fund.json", "w") as f:
            json.dump({s: [v[0].tolist(), v[1].tolist()] for s, v in self.fund.items()}, f)

    @classmethod
    def load(cls, path) -> Daily:
        z = np.load(str(path) + (".npz" if not str(path).endswith(".npz") else ""), allow_pickle=False)
        fj = json.loads(open(str(path) + ".fund.json").read()) if os.path.exists(str(path) + ".fund.json") else {}
        fund = {s: (np.array(v[0], dtype=np.int64), np.array(v[1], dtype=float)) for s, v in fj.items()}
        return cls(list(z["syms"]), z["days"], z["C"], z["fresh"], z["turn"], z["F"], z["first"], fund)


def _from_bars(syms, bars: dict, fund: dict, d0: int, d1: int, bar_ms: int) -> Daily:
    """bars: sym -> (open ts ms, close, turnover) of bars of length bar_ms."""
    D, K = d1 - d0 + 1, len(syms)
    C = np.full((D, K), np.nan)
    fresh = np.zeros((D, K), bool)
    turn = np.zeros((D, K))
    F = np.zeros((D, K))
    first = np.full(K, 10**9, dtype=np.int64)
    t01 = (np.arange(d0, d1 + 1) * DAY_MS + H_MS).astype(np.int64)
    for k, s in enumerate(syms):
        if s not in bars:
            continue
        ts, cl, tv = bars[s]
        if not len(ts):
            continue
        first[k] = int(ts[0] // DAY_MS)
        ce = ts + bar_ms                              # close time
        i = np.searchsorted(ce, t01, side="right") - 1   # last bar closed at or before 01:00
        ok = i >= 0
        C[ok, k] = cl[i[ok]]
        fresh[ok, k] = (t01[ok] - ce[i[ok]]) < H_MS
        dd = (ts // DAY_MS - d0).astype(np.int64)
        m = (dd >= 0) & (dd < D)
        np.add.at(turn[:, k], dd[m], tv[m])
        if s in fund:
            ft, fr = fund[s]
            j = np.searchsorted(t01, ft, side="left") - 1   # settlement in (01:00 d, 01:00 d+1] -> row d
            mm = (j >= 0) & (j < D) & (ft > t01[np.clip(j, 0, D - 1)])
            np.add.at(F[:, k], j[mm], fr[mm])
    return Daily(list(syms), np.arange(d0, d1 + 1), C, fresh, turn, F, first, fund)


def build_L() -> Daily:
    from ai_trader.research import port_study as PS
    from ai_trader.storage.lake import Lake

    PS._cap_duckdb()
    lake = Lake()
    bars, fund = {}, {}
    for s in UNIVERSE:
        b = lake.bars(s, "1h", AS_OF_L).filter(pl.col("close_ts") <= AS_OF_L).sort("event_ts")
        b = b.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), "close", "turnover").unique("ts", keep="last").sort("ts")
        bars[s] = (b["ts"].to_numpy().astype(np.int64), b["close"].to_numpy().astype(float), b["turnover"].to_numpy().astype(float))
    f = lake.read_asof("funding", AS_OF_L, symbols=list(UNIVERSE), filters={"venue": "bybit"}).select("symbol", "event_ts", "rate")
    for s in UNIVERSE:
        g = f.filter(pl.col("symbol") == s).unique("event_ts", keep="last").sort("event_ts")
        fund[s] = (g["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), g["rate"].cast(pl.Float64).to_numpy())
    d0 = (date(2020, 3, 1) - EPOCH).days
    d1 = (AS_OF_L.date() - EPOCH).days - 1
    return _from_bars(list(UNIVERSE), bars, fund, d0, d1, H_MS)


def build_W() -> Daily:
    syms = sorted(os.path.basename(f)[:-8] for f in glob.glob(str(ALTWK / "k15" / "*.parquet")))
    syms = [s for s in syms if s != "SPYUSDT"]
    d0 = (date(2024, 12, 1) - EPOCH).days
    d1 = (date(2026, 12, 18) - EPOCH).days
    parts = []
    for a in range(0, len(syms), 40):        # chunks keep the 15m bars of only 40 names in memory
        bars, fund = {}, {}
        for s in syms[a: a + 40]:
            d = pl.read_parquet(ALTWK / "k15" / f"{s}.parquet", columns=["ts", "close", "turnover"]).unique("ts", keep="last").sort("ts")
            bars[s] = (d["ts"].to_numpy().astype(np.int64), d["close"].to_numpy().astype(float), d["turnover"].to_numpy().astype(float))
            fp = ALTWK / "funding" / f"{s}.parquet"
            if fp.is_file():
                g = pl.read_parquet(fp).unique("ts", keep="last").sort("ts")
                fund[s] = (g["ts"].to_numpy().astype(np.int64), g["rate"].to_numpy().astype(float))
        parts.append(_from_bars(syms[a: a + 40], bars, fund, d0, d1, 15 * 60_000))
        del bars
    return Daily([s for p in parts for s in p.syms], parts[0].days, np.hstack([p.C for p in parts]), np.hstack([p.fresh for p in parts]),
                 np.hstack([p.turn for p in parts]), np.hstack([p.F for p in parts]), np.concatenate([p.first for p in parts]),
                 {k: v for p in parts for k, v in p.fund.items()})


def panel(u: str, rebuild: bool = False) -> Daily:
    p = XOUT / f"xs_daily_{u}"
    if not rebuild and os.path.exists(str(p) + ".npz"):
        return Daily.load(p)
    XOUT.mkdir(parents=True, exist_ok=True)
    dl = build_L() if u == "L" else build_W()
    dl.save(p)
    return dl


# ====================================================================== signals and the book


def signal(dl: Daily, w_days: int) -> np.ndarray:
    """(D, K) mean annualised rate over settlements in (00:00 d - W, 00:00 d], NaN with < 3 prints."""
    D, K = dl.C.shape
    S = np.full((D, K), np.nan)
    t0 = dl.days.astype(np.int64) * DAY_MS
    for k, s in enumerate(dl.syms):
        if s not in dl.fund or len(dl.fund[s][0]) < 3:
            continue
        ts, r = dl.fund[s]
        ivl = np.r_[8.0, np.clip(np.diff(ts) / H_MS, 1.0, 8.0)]
        a = r * 8760.0 / ivl
        cs = np.r_[0.0, np.cumsum(a)]
        i1 = np.searchsorted(ts, t0, side="right")
        i0 = np.searchsorted(ts, t0 - w_days * DAY_MS, side="right")
        n = i1 - i0
        ok = n >= 3
        S[ok, k] = (cs[i1[ok]] - cs[i0[ok]]) / n[ok]
    return S


def betas(dl: Daily, win: int = 60) -> np.ndarray:
    """(D, K) shrunk BTC beta known at 01:00 d: OLS on daily returns r(d-win+1..d), r(d) = C(d) / C(d-1) - 1."""
    D, K = dl.C.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        R = dl.C[1:] / dl.C[:-1] - 1
    R = np.vstack([np.full((1, K), np.nan), R])
    b = dl.syms.index("BTCUSDT")
    m = R[:, b]
    B = np.full((D, K), np.nan)
    for d in range(win, D):
        x = m[d - win + 1: d + 1]
        Y = R[d - win + 1: d + 1]
        ok = np.isfinite(Y) & np.isfinite(x)[:, None]
        n = ok.sum(axis=0)
        xm = np.where(ok, x[:, None], 0.0)
        ym = np.where(ok, Y, 0.0)
        sx, sy = xm.sum(0), ym.sum(0)
        sxx, sxy = (xm * xm).sum(0), (xm * ym).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            bh = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        bh = np.where(n >= 30, bh, np.nan)
        B[d] = np.clip(0.5 * bh + 0.5, 0.2, 3.0)
    return np.where(np.isfinite(B), B, 1.0)


def med30(turn: np.ndarray) -> np.ndarray:
    D, K = turn.shape
    out = np.full((D, K), np.nan)
    for d in range(30, D):
        out[d] = np.median(turn[d - 30: d], axis=0)
    return out


def eligibility(dl: Daily, S: np.ndarray, u: str, M30: np.ndarray) -> np.ndarray:
    age = dl.days[:, None] - dl.first[None, :]
    nxt = np.vstack([dl.C[1:], np.full((1, dl.C.shape[1]), np.nan)])
    return (dl.fresh & np.isfinite(dl.C) & np.isfinite(nxt) & (age >= LIST_D) & np.isfinite(S)
            & np.nan_to_num(M30 >= MIN_TURN[u], nan=False))


@dataclass
class Book:
    days: np.ndarray
    net: np.ndarray
    price: np.ndarray
    funding: np.ndarray
    cost: np.ndarray
    turnover: np.ndarray
    n_long: np.ndarray
    n_short: np.ndarray
    beta_net: np.ndarray
    entries: int
    contrib: dict           # sym -> {"price", "funding", "cost"} per segment
    leg: dict               # {"long"/"short": {"price", "funding"}} per segment


def run_book(dl: Daily, S: np.ndarray, E: np.ndarray, Bt: np.ndarray, M30: np.ndarray, q: float, maker: bool = False,
             beta_neutral: bool = True, d_from: date | None = None, d_to: date | None = None, hedge_btc: bool = False) -> Book:
    """hedge_btc (round 2, H-CARRYX-10): only the short leg is ranked (BTC excluded from it); the long leg is the BTC perp,
    sized so the book is beta-neutral (short total 1 / (1 + beta_S), BTC beta_S / (1 + beta_S))."""
    D, K = dl.C.shape
    jb = dl.syms.index("BTCUSDT")
    with np.errstate(invalid="ignore", divide="ignore"):
        nxt = np.vstack([dl.C[1:], np.full((1, K), np.nan)])
        R = nxt / dl.C - 1
    c = np.where(M30 >= TIERS[0][0], TIERS[0][1], np.where(M30 >= TIERS[1][0], TIERS[1][1], TIERS[2][1]))
    c = (MAKER + 0.0 * c) if maker else (TAKER + c)
    band = min(2 * q, 0.5)
    i0 = 0 if d_from is None else int(np.searchsorted(dl.days, (d_from - EPOCH).days))
    i1 = D - 1 if d_to is None else int(np.searchsorted(dl.days, (d_to - EPOCH).days, side="right"))
    w_prev = np.zeros(K)
    side = np.zeros(K, dtype=np.int8)
    cols = {k: np.zeros(i1 - i0) for k in ("net", "price", "funding", "cost", "turnover", "beta_net")}
    nl, ns = np.zeros(i1 - i0, dtype=np.int64), np.zeros(i1 - i0, dtype=np.int64)
    entries = 0
    contrib = {s: {"IS": np.zeros(3), "HO": np.zeros(3)} for s in dl.syms}
    leg = {g: {"IS": np.zeros(2), "HO": np.zeros(2)} for g in ("long", "short")}
    for t, d in enumerate(range(i0, i1)):
        e = E[d]
        n = int(e.sum())
        w = np.zeros(K)
        if n >= MIN_NAMES:
            s = S[d].copy()
            if hedge_btc:
                e = e.copy()
                e[jb] = False
                n = int(e.sum())
                eb = bool(E[d, jb])
            idx = np.where(e)[0]
            order = np.argsort(np.argsort(s[idx], kind="stable"), kind="stable")
            p = np.full(K, np.nan)
            p[idx] = (order + 1) / n
            new = np.zeros(K, dtype=np.int8)
            stay_l = (side == 1) & e & (p <= band) if not hedge_btc else np.zeros(K, bool)
            stay_s = (side == -1) & e & (p >= 1 - band)
            new[stay_l] = 1
            new[stay_s] = -1
            new[e & (p <= q)] = 1
            new[e & (p >= 1 - q)] = -1
            if hedge_btc:
                new[new == 1] = 0
                new[jb] = 1 if ((new == -1).any() and eb) else 0
            entries += int(((new != 0) & (new != side)).sum())
            side = new
            lo, sh = side == 1, side == -1
            if lo.any() and sh.any():
                bl, bs = (Bt[d, lo].mean(), Bt[d, sh].mean()) if beta_neutral else (1.0, 1.0)
                L, Sx = bs / (bl + bs), bl / (bl + bs)
                w[lo] = L / lo.sum()
                w[sh] = -Sx / sh.sum()
            else:
                side = np.zeros(K, dtype=np.int8)
        else:
            side = np.zeros(K, dtype=np.int8)
        dw = np.abs(w - w_prev)
        cost_i = dw * np.nan_to_num(c[d], nan=TAKER + TIERS[2][1])
        r = np.nan_to_num(R[d])
        pr_i = w * r
        fu_i = -w * dl.F[d]
        cols["price"][t] = pr_i.sum()
        cols["funding"][t] = fu_i.sum()
        cols["cost"][t] = cost_i.sum()
        cols["net"][t] = pr_i.sum() + fu_i.sum() - cost_i.sum()
        cols["turnover"][t] = dw.sum()
        cols["beta_net"][t] = float((w * Bt[d]).sum())
        nl[t], ns[t] = int((w > 0).sum()), int((w < 0).sum())
        seg = "IS" if dl.days[d] < CUT_D else "HO"
        for k in np.nonzero((w != 0) | (dw != 0))[0]:
            contrib[dl.syms[k]][seg] += (pr_i[k], fu_i[k], cost_i[k])
        for g, m in (("long", w > 0), ("short", w < 0)):
            leg[g][seg] += (pr_i[m].sum(), fu_i[m].sum())
        wd = w * (1 + r)
        g = np.abs(wd).sum()
        w_prev = wd / g if g > 0 else np.zeros(K)
    return Book(dl.days[i0:i1], cols["net"], cols["price"], cols["funding"], cols["cost"], cols["turnover"], nl, ns,
                cols["beta_net"], entries, contrib, leg)


# ====================================================================== statistics


def nw_t(x: np.ndarray, lag: int = NW_LAG) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20 or x.std() == 0:
        return float("nan")
    u = x - x.mean()
    v = u @ u / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def p_one(t: float) -> float:
    from scipy.stats import norm

    return float(norm.sf(t)) if np.isfinite(t) else float("nan")


def stats(x: np.ndarray, days: np.ndarray | None = None) -> dict:
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return {"days": n}
    c = np.cumsum(x)
    dd = c - np.maximum.accumulate(np.r_[0.0, c])[1:]
    uw, run, best = dd < -1e-12, 0, 0
    for u in uw:
        run = run + 1 if u else 0
        best = max(best, run)
    q = np.sort(x)
    sd = x.std(ddof=1)
    t = nw_t(x)
    out = {"days": n, "ann_ret": float(x.mean() * 365), "ann_vol": float(sd * math.sqrt(365)),
           "sharpe": float(x.mean() / sd * math.sqrt(365)) if sd > 0 else float("nan"), "nw_t": t, "p_one": p_one(t),
           "max_dd": float(dd.min()), "worst_day": float(x.min()), "cvar_1pct": float(q[: max(1, int(0.01 * n))].mean()),
           "cvar_5pct": float(q[: max(1, int(0.05 * n))].mean()), "longest_underwater_days": int(best)}
    if days is not None:
        yrs = np.array([(EPOCH + timedelta(days=int(d))).year for d in days])
        out["by_year"] = {str(y): {"ret": float(x[yrs == y].sum()), "sharpe": float(x[yrs == y].mean() / x[yrs == y].std(ddof=1) * math.sqrt(365))
                                   if (yrs == y).sum() > 2 and x[yrs == y].std(ddof=1) > 0 else None} for y in sorted(set(yrs.tolist()))}
    return out


def seg_masks(days: np.ndarray, u: str) -> dict:
    lo = (FIRST_DAY[u] - EPOCH).days
    hi = (LAST_DAY[u] - EPOCH).days
    return {"IS": (days >= lo) & (days < CUT_D), "HO": (days >= CUT_D) & (days <= hi)}


def summarize(b: Book, u: str, segs=("IS",)) -> dict:
    m = seg_masks(b.days, u)
    out = {}
    for sg in segs:
        k = m[sg]
        if not k.any():
            continue
        f = 365.0 / k.sum()
        out[sg] = {"net": stats(b.net[k], b.days[k]), "funding_minus_cost": stats(b.funding[k] - b.cost[k]),
                   "price": stats(b.price[k]),
                   "decomp_ann": {"funding": float(b.funding[k].sum() * f), "price": float(b.price[k].sum() * f), "cost": float(-b.cost[k].sum() * f),
                                  "net": float(b.net[k].sum() * f)},
                   "turnover_ann": float(b.turnover[k].sum() * f), "mean_cost_per_unit_traded_bp": float(1e4 * b.cost[k].sum() / max(b.turnover[k].sum(), 1e-12)),
                   "mean_names_long": float(b.n_long[k].mean()), "mean_names_short": float(b.n_short[k].mean()),
                   "share_days_active": float(((b.n_long[k] + b.n_short[k]) > 0).mean()), "mean_beta_net": float(b.beta_net[k].mean()),
                   "legs_ann": {g: {"price": float(v[sg][0] * f), "funding": float(v[sg][1] * f)} for g, v in b.leg.items()}}
    out["entries_total"] = b.entries
    return out


def per_name(b: Book, seg: str = "IS", min_abs: float = 1e-9) -> dict:
    from scipy.stats import binomtest

    net = {s: float(v[seg][0] + v[seg][1] - v[seg][2]) for s, v in b.contrib.items() if np.abs(v[seg]).sum() > min_abs}
    k = sum(1 for x in net.values() if x > 0)
    n = len(net)
    top = sorted(net.items(), key=lambda kv: kv[1])
    return {"names": n, "positive": k, "binom_p_one": float(binomtest(k, n, 0.5, alternative="greater").pvalue) if n else None,
            "worst5": top[:5], "best5": top[-5:], "share_of_net_top5": float(sum(v for _, v in top[-5:]) / max(sum(net.values()), 1e-12)) if net else None}


def dsr(sr_day: float, n: int, n_trials: int, var_sr: float, skew: float, kurt: float) -> float:
    """Bailey-Lopez de Prado deflated Sharpe (daily SR units)."""
    from scipy.stats import norm

    g = 0.5772156649
    e = math.sqrt(max(var_sr, 1e-12)) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * math.e)))
    den = math.sqrt(max(1e-12, 1 - skew * sr_day + (kurt - 1) / 4 * sr_day ** 2))
    return float(norm.cdf((sr_day - e) * math.sqrt(n - 1) / den))


# ====================================================================== the study


def wf_select(books: dict, u: str, min_hist: int = 180) -> np.ndarray:
    """Quarterly walk-forward: at each quarter start pick the grid cell with the best expanding Sharpe on days before it
    (>= min_hist days); the stream is that cell's P&L over the quarter (zero before the first pick)."""
    keys = list(books)
    days = books[keys[0]].days
    X = np.column_stack([books[k].net for k in keys])
    out = np.zeros(len(days))
    lo = (FIRST_DAY[u] - EPOCH).days
    qs = [d for d in range(len(days)) if (EPOCH + timedelta(days=int(days[d]))).day == 1 and (EPOCH + timedelta(days=int(days[d]))).month in (1, 4, 7, 10)]
    picks = []
    for a, d in enumerate(qs):
        hist = (days < days[d]) & (days >= lo)
        if hist.sum() < min_hist:
            continue
        H = X[hist]
        sr = H.mean(0) / np.where(H.std(0) > 0, H.std(0), np.inf)
        j = int(np.argmax(sr))
        e = qs[a + 1] if a + 1 < len(qs) else len(days)
        out[d:e] = X[d:e, j]
        picks.append((str(EPOCH + timedelta(days=int(days[d]))), keys[j]))
    return out, picks


def study(u: str, seg: str) -> dict:
    dl = panel(u)
    M30 = med30(dl.turn)
    Bt = betas(dl)
    sigs = {w: signal(dl, w) for w in GRID_W}
    segs = ("IS",) if seg == "is" else ("IS", "HO")
    books, res = {}, {"universe": u, "names": len(dl.syms), "cells": {}}
    for q in GRID_Q:
        for w in GRID_W:
            E = eligibility(dl, sigs[w], u, M30)
            b = run_book(dl, sigs[w], E, Bt, M30, q)
            key = f"q{q:.2f}_w{w}"
            books[key] = b
            res["cells"][key] = summarize(b, u, segs)
            print(u, key, {sg: round(res["cells"][key][sg]["net"]["sharpe"], 2) for sg in segs if sg in res["cells"][key]}, flush=True)
    pk = f"q{PRIMARY[0]:.2f}_w{PRIMARY[1]}"
    b = books[pk]
    E = eligibility(dl, sigs[PRIMARY[1]], u, M30)
    res["primary"] = pk
    res["eligible_names_mean_IS"] = float(E[seg_masks(dl.days, u)["IS"][: len(E)]].sum(1).mean())
    res["per_name"] = {sg: per_name(b, sg) for sg in segs}
    # sensitivities on the primary
    res["sens"] = {}
    for nm, kw in (("maker", {"maker": True}), ("no_beta_neutral", {"beta_neutral": False})):
        res["sens"][nm] = summarize(run_book(dl, sigs[PRIMARY[1]], E, Bt, M30, PRIMARY[0], **kw), u, segs)
    # placebo: stale signal (shifted 30 / 90 days)
    res["placebo"] = {}
    for lag in (30, 90):
        Sst = np.vstack([np.full((lag, len(dl.syms)), np.nan), sigs[PRIMARY[1]][:-lag]])
        Est = E & np.isfinite(Sst)
        res["placebo"][f"stale_{lag}d"] = summarize(run_book(dl, Sst, Est, Bt, M30, PRIMARY[0]), u, segs)
    # neighbourhood + walk-forward selection
    m = seg_masks(b.days, u)
    for sg in segs:
        avg = np.mean([books[k].net for k in books], axis=0)
        res.setdefault("neighbourhood", {})[sg] = {"positive_cells": sum(1 for k in books if books[k].net[m[sg]].mean() > 0), "cells": len(books),
                                                   "cell_average": stats(avg[m[sg]])}
    wf, picks = wf_select(books, u)
    res["wf_select"] = {sg: stats(wf[m[sg]], b.days[m[sg]]) for sg in segs}
    res["wf_picks"] = picks
    # deflated Sharpe on the primary, IS
    from scipy.stats import kurtosis, skew

    x = b.net[m["IS"]]
    srs = [books[k].net[m["IS"]].mean() / books[k].net[m["IS"]].std(ddof=1) for k in books]
    res["dsr_IS"] = {"n_trials": N_TRIALS, "var_sr_day": float(np.var(srs, ddof=1)),
                     "dsr": dsr(x.mean() / x.std(ddof=1), len(x), N_TRIALS, float(np.var(srs, ddof=1)), float(skew(x)), float(kurtosis(x, fisher=False)))}
    XOUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"day": b.days, "net": b.net, "price": b.price, "funding": b.funding, "cost": b.cost, "n_long": b.n_long,
                  "n_short": b.n_short}).write_parquet(XOUT / f"xs_{u}_primary_{seg}.parquet")
    pl.DataFrame({"day": b.days, "wf": wf}).write_parquet(XOUT / f"xs_{u}_wf_{seg}.parquet")
    return res


def describe(u: str, seg: str) -> dict:
    """D1 (descriptive, registered): the payment itself. Per eligible name-day, the 7-day mean annualised funding s7 vs the
    hurdle a spot-hedged holder must clear over a 30-day hold, c_rt x 365 / 30 with c_rt = 2 x (spot 10 bp + perp 5.5 bp
    + 2 x the perp tier half-spread) (the perp tier stands in for the unknown spot tier: optimistic for thin alts); the
    share of name-days above it and the mean s7 there; the cross-sectional spread of s7 (top minus bottom quintile mean)
    and its persistence (rank correlation of s7(d) with the realised mean annualised funding over the next 7 days)."""
    from scipy.stats import spearmanr

    dl = panel(u)
    M30 = med30(dl.turn)
    S7 = signal(dl, 7)
    E = eligibility(dl, S7, u, M30)
    tier = np.where(M30 >= TIERS[0][0], TIERS[0][1], np.where(M30 >= TIERS[1][0], TIERS[1][1], TIERS[2][1]))
    hurdle = 2 * (10e-4 + 5.5e-4 + 2 * tier) * 365 / 30
    # realised next-7-day mean annualised funding: forward-looking OUTCOME, used only for the persistence statistic
    t0 = dl.days.astype(np.int64) * DAY_MS
    R7 = np.full_like(S7, np.nan)
    for k, s in enumerate(dl.syms):
        if s not in dl.fund or len(dl.fund[s][0]) < 3:
            continue
        ts, r = dl.fund[s]
        a = r * 8760.0 / np.r_[8.0, np.clip(np.diff(ts) / H_MS, 1.0, 8.0)]
        cs = np.r_[0.0, np.cumsum(a)]
        i0 = np.searchsorted(ts, t0, side="right")
        i1 = np.searchsorted(ts, t0 + 7 * DAY_MS, side="right")
        n = i1 - i0
        R7[n >= 3, k] = (cs[i1[n >= 3]] - cs[i0[n >= 3]]) / n[n >= 3]
    m = seg_masks(dl.days, u)
    out = {}
    for sg in (("IS",) if seg == "is" else ("IS", "HO")):
        rows = np.where(m[sg])[0]
        above, n_nd, spread, rho, s_above = 0, 0, [], [], []
        for d in rows[::1]:
            e = E[d]
            if e.sum() < MIN_NAMES:
                continue
            s, h = S7[d, e], hurdle[d, e]
            n_nd += len(s)
            above += int((s > h).sum())
            s_above += list(s[s > h])
            qs = np.sort(s)
            k = max(1, int(round(0.2 * len(s))))
            spread.append(qs[-k:].mean() - qs[:k].mean())
            ok = np.isfinite(R7[d, e])
            if d % 7 == 0 and ok.sum() >= MIN_NAMES:
                rho.append(spearmanr(s[ok], R7[d, e][ok]).statistic)
        out[sg] = {"name_days": n_nd, "share_above_hedged_hurdle_30d": above / max(n_nd, 1),
                   "mean_s7_when_above": float(np.mean(s_above)) if s_above else None,
                   "xs_spread_q5_minus_q1_mean": float(np.mean(spread)) if spread else None,
                   "xs_spread_median": float(np.median(spread)) if spread else None,
                   "rank_persistence_7d_mean": float(np.nanmean(rho)) if rho else None, "rank_persistence_weeks": len(rho),
                   "hurdle_median": float(np.nanmedian(hurdle[rows][E[rows]])) if E[rows].any() else None}
    return out


def study_short(u: str, seg: str) -> dict:
    """Round 2 (H-CARRYX-10 / 10L): the primary cell's short leg (top q 0.20 by 7-day funding, bands as round 1) hedged
    beta-neutrally with a long BTC perp; maker sensitivity and stale-signal placebos; IS (seen in the round-1 leg
    decomposition, so in-sample for the selection) and HO (the verdict)."""
    dl = panel(u)
    M30 = med30(dl.turn)
    Bt = betas(dl)
    S = signal(dl, PRIMARY[1])
    E = eligibility(dl, S, u, M30)
    segs = ("IS",) if seg == "is" else ("IS", "HO")
    b = run_book(dl, S, E, Bt, M30, PRIMARY[0], hedge_btc=True)
    res = {"universe": u, "cell": "short_top_q0.20_w7_btc_hedge", "summary": summarize(b, u, segs), "per_name": {sg: per_name(b, sg) for sg in segs}}
    res["sens"] = {"maker": summarize(run_book(dl, S, E, Bt, M30, PRIMARY[0], maker=True, hedge_btc=True), u, segs)}
    res["placebo"] = {}
    for lag in (30, 90):
        Sst = np.vstack([np.full((lag, len(dl.syms)), np.nan), S[:-lag]])
        res["placebo"][f"stale_{lag}d"] = summarize(run_book(dl, Sst, E & np.isfinite(Sst), Bt, M30, PRIMARY[0], hedge_btc=True), u, segs)
    from scipy.stats import kurtosis, skew

    m = seg_masks(b.days, u)
    x = b.net[m["IS"]]
    res["dsr_IS"] = {"n_trials": 64, "dsr": dsr(x.mean() / x.std(ddof=1), len(x), 64, 0.00014 if u == "L" else 0.00144, float(skew(x)), float(kurtosis(x, fisher=False))),
                     "note": "var_sr from the round-1 cells of the same universe"}
    pl.DataFrame({"day": b.days, "net": b.net, "price": b.price, "funding": b.funding, "cost": b.cost, "n_short": b.n_short}).write_parquet(XOUT / f"xs_short_{u}_{seg}.parquet")
    return res


N_TRIALS = 60   # carry family: CARRY-F 8 + 3, H-C1 2, H-WS08-17 1, XVF 24, CARRYX r1 cells 22 (registration)


def _js(o):  # noqa: ANN001
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="carryx.xs")
    ap.add_argument("cmd", choices=["build", "run", "describe", "short"])
    ap.add_argument("--u", default="LW")
    ap.add_argument("--seg", default="is", choices=["is", "ho"])
    a = ap.parse_args(argv)
    if a.cmd == "build":
        for u in a.u:
            dl = panel(u, rebuild=True)
            print(u, len(dl.syms), dl.C.shape, flush=True)
        return
    if a.cmd == "describe":
        out = {u: describe(u, a.seg) for u in a.u}
        XOUT.mkdir(parents=True, exist_ok=True)
        (XOUT / f"xs_describe_{a.seg}.json").write_text(json.dumps(out, indent=1, default=_js), encoding="utf-8")
        print(json.dumps(out, indent=1, default=_js))
        return
    if a.cmd == "short":
        out = {u: study_short(u, a.seg) for u in a.u}
        XOUT.mkdir(parents=True, exist_ok=True)
        (XOUT / f"xs_short_results_{a.seg}.json").write_text(json.dumps(out, indent=1, default=_js), encoding="utf-8")
        return
    out = {}
    for u in a.u:
        out[u] = study(u, a.seg)
    XOUT.mkdir(parents=True, exist_ok=True)
    (XOUT / f"xs_results_{a.seg}.json").write_text(json.dumps(out, indent=1, default=_js), encoding="utf-8")


if __name__ == "__main__":
    main()
