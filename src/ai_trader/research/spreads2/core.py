"""SPREADS2 core: replication deviations, fair-value models, one z-band rule, cost levels, alternating-section folds.

Everything declared in research/hypotheses_pending/SPREADS2.yaml (H-S2-1..5) before any number was computed.

Deviation d(t) = log(actual) - log(replicated), hedge ratio from theory, never a regression:
  log   (same underlying beta 1, NAV, controls)  d = log P_A - log P_B
  cal   (dated future A vs perp B)               d = log(F / P) - c(t) tau(t), c = trailing 7-day perp funding annualised
  letf  (daily-reset leveraged ETFs)             d = log x_A - log x_B, x = 1 + (P / P_close - 1) / k, re-anchored at every
                                                 US close (d = 0 at the anchor by construction)
Models of the fair value m(t): S = training mean of d; C = OLS a + b'x(t-1) on 4 declared regressors; E = EWMA of d.
Rule: e = d - m, sigma = robust rolling sd of d (1 day, lagged); enter |e| > z sigma (both legs printed), exit when e crosses
0, at the time stop or (letf) at the next US close; 1 bar between signal and fill. P&L in bp of leg-A notional (simple
returns: dollar P&L), funding charged on held positions.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.pairs import universe as U
from ai_trader.research.pairs.spread import gearing, implied_log_index, session_flags

ROOT = U.ROOT
RAW_DIRS = (ROOT / "data" / "research" / "pairs" / "raw" / "bybit", ROOT / "data" / "research" / "tsx" / "raw" / "bybit")
OUT = ROOT / "data" / "research" / "spreads2"
CUT = pd.Timestamp("2026-07-01", tz="UTC")
BAR = pd.Timedelta(minutes=5)
DAY = 288  # 5 m bars a day
Z = (1.5, 2.0, 3.0)
H = 12  # bars an hour
FAMILY = {  # time stops (bars) and EWMA half-life (bars) per family
    "SAME": {"stops": (H, 4 * H, 24 * H), "hl": DAY},
    "NAV": {"stops": (H, 4 * H, 24 * H), "hl": DAY},
    "LETF": {"stops": (H, 4 * H, 24 * H), "hl": DAY},
    "CAL": {"stops": (4 * H, 24 * H, 72 * H), "hl": 3 * DAY},
    "CTRL": {"stops": (4 * H, 24 * H, 72 * H), "hl": 3 * DAY},
}
REGRESSORS = ("fund_diff_24h", "ret_b_24h", "rv_b_24h", "btc_dd_30d")
AS_BP = 2.0  # maker adverse selection at 60 s, net of the edge vs mid (SPREADMM: +1.9 edge, -3.9 at 60 s)
FEES = {"crypto": (2.0, 5.5), "tradfi": (0.0, 2.75)}  # VIP0 (maker, taker) bp, config/fees.yaml
LEVELS = ("TT", "MT", "MM", "VIP", "REB")
TRADFI_FALLBACK = {"SPCXUSDT", "TSLAUSDT"}


@dataclass(frozen=True)
class PS:
    pid: str
    a: str
    b: str
    family: str
    kind: str = "log"  # log | cal | letf
    k_a: float = 1.0
    k_b: float = 1.0
    expiry: str = ""
    long: bool = False  # PAIRS history label: folds on pre-cutoff history + clean_holdout read once
    identity: str = ""

    @property
    def control(self) -> bool:
        return self.family == "CTRL"


_TOK = "1 troy oz of gold each (mint / redeem)"
PAIRS: list[PS] = [
    PS("XAUT_PAXG", "XAUTUSDT", "PAXGUSDT", "SAME", long=True, identity=f"XAUT = PAXG: {_TOK}; d = log XAUT - log PAXG"),
    PS("XAUT_XAU", "XAUTUSDT", "XAUUSDT", "SAME", long=True, identity="XAUT = spot gold x (1 + token premium); d = log XAUT - log XAU"),
    PS("PAXG_XAU", "PAXGUSDT", "XAUUSDT", "SAME", long=True, identity="PAXG = spot gold x (1 + token premium); d = log PAXG - log XAU"),
    PS("BTC_USDC", "BTCUSDT", "BTCPERP", "SAME", long=True, identity="BTC in USDT = BTC in USDC x USDC/USDT; d = log BTCUSDT - log BTCPERP"),
    PS("ETH_USDC", "ETHUSDT", "ETHPERP", "SAME", long=True, identity="as BTC_USDC for ETH"),
    PS("XAUT_USDC", "XAUTUSDT", "XAUTPERP", "SAME", identity="XAUT in USDT = XAUT in USDC; d = log ratio"),
    PS("PAXG_USDC", "PAXGUSDT", "PAXGPERP", "SAME", identity="PAXG in USDT = PAXG in USDC; d = log ratio"),
    PS("BTC_CAL", "BTCUSDT-26MAR27", "BTCUSDT", "CAL", kind="cal", expiry="2027-03-26 08:00",
       identity="F = P exp(c tau) (cash and carry, c = funding-implied carry); d = log(F/P) - c tau"),
    PS("XAUT_CAL", "XAUTUSDT-25DEC26", "XAUTUSDT", "CAL", kind="cal", expiry="2026-12-25 08:00",
       identity="as BTC_CAL, delivery 2026-12-25"),
    PS("SOXL_SOXX", "SOXLUSDT", "SOXXUSDT", "LETF", kind="letf", k_a=3, k_b=1,
       identity="I(t) = I(c)(1 + (P/P_c - 1)/k): SOXL k 3 and SOXX k 1 imply the same index; d = log x_SOXL - log x_SOXX"),
    PS("NVDL_NVDA", "NVDLUSDT", "NVDAUSDT", "LETF", kind="letf", k_a=2, k_b=1, identity="NVDL k 2 on NVDA; d as SOXL_SOXX"),
    PS("CONL_COIN", "CONLUSDT", "COINUSDT", "LETF", kind="letf", k_a=2, k_b=1, identity="CONL k 2 on COIN; d as SOXL_SOXX"),
    PS("TQQQ_QQQ", "TQQQUSDT", "QQQUSDT", "LETF", kind="letf", k_a=3, k_b=1, identity="TQQQ k 3 on the Nasdaq-100 (QQQ k 1)"),
    PS("SOXL_SOXS", "SOXLUSDT", "SOXSUSDT", "LETF", kind="letf", k_a=3, k_b=-3, identity="SOXL k 3 vs SOXS k -3 (SOXL vs -SOXS)"),
    PS("IBIT_BTC", "IBITUSDT", "BTCUSDT", "NAV", identity="IBIT = BTC per share x BTC (NAV, AP creation); d = log IBIT - log BTC"),
    PS("BZ_CL", "BZUSDT", "CLUSDT", "CTRL", long=True, identity="none intraday (export arbitrage over weeks): control"),
    PS("SPCX_TSLA", "SPCXUSDT", "TSLAUSDT", "CTRL", identity="none (merger terminated): control"),
]
BY_ID = {p.pid: p for p in PAIRS}
REPL = [p.pid for p in PAIRS if not p.control]
LONG_REPL = [p.pid for p in PAIRS if p.long and not p.control]


# ------------------------------------------------------------------------------------------------------------ data
def _file(name: str) -> Path | None:
    for d in RAW_DIRS:
        if (d / name).is_file():
            return d / name
    return None


def klines(sym: str) -> pd.DataFrame:
    p = _file(f"last_5m_{sym}.parquet")
    if p is None:
        raise FileNotFoundError(sym)
    return pd.read_parquet(p, columns=["event_ts", "close", "turnover"]).drop_duplicates("event_ts").set_index("event_ts").sort_index()


def funding(sym: str) -> pd.DataFrame:
    p = _file(f"funding_{sym}.parquet")
    return pd.read_parquet(p) if p is not None else pd.DataFrame(columns=["event_ts", "rate"])


def half_spread_bp(sym: str) -> float:
    vals = []
    for d in RAW_DIRS:
        f = d / "book_snapshots.jsonl"
        if f.is_file():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip() and f'"{sym}"' in line:
                    r = json.loads(line)
                    if r.get("symbol") == sym and r.get("spread_bp") is not None:
                        vals.append(float(r["spread_bp"]))
    return float(np.median(vals) / 2) if vals else float("nan")


def fee_class(sym: str) -> str:
    st = (U.instruments().get(sym, {}) or {}).get("symbolType") or ""
    if st in ("ETF", "stock", "commodity") or sym in TRADFI_FALLBACK:
        return "tradfi"
    return "crypto"


def leg_costs(sym: str) -> dict:
    mk, tk = FEES[fee_class(sym)]
    hs = half_spread_bp(sym)
    slip = max(1.0, hs if np.isfinite(hs) else 1.0)
    return {"class": fee_class(sym), "maker_fee": mk, "taker_fee": tk, "half_spread": hs, "taker": tk + slip,
            "maker": mk + AS_BP, "maker_vip": 0.0 + AS_BP, "maker_reb": -0.5 + AS_BP}


def level_costs(ca: dict, cb: dict, thin: str) -> dict[str, tuple[float, float]]:
    """All-in bp per fill (leg A, leg B) at each cost level. MT makes the thinner leg and takes the other."""
    mt = (ca["maker"], cb["taker"]) if thin == "a" else (ca["taker"], cb["maker"])
    return {"TT": (ca["taker"], cb["taker"]), "MT": mt, "MM": (ca["maker"], cb["maker"]),
            "VIP": (ca["maker_vip"], cb["maker_vip"]), "REB": (ca["maker_reb"], cb["maker_reb"])}


def letf_deviation(ac: np.ndarray, bc: np.ndarray, is_close: np.ndarray, k_a: float, k_b: float) -> np.ndarray:
    """d = log x_A - log x_B, x = 1 + (P / P_c - 1) / k with c = the last US close strictly before the bar (NaN before
    the first close). 0 whenever both funds obey their daily-reset arithmetic on the same index."""
    s = implied_log_index(ac, is_close, k_a) - implied_log_index(bc, is_close, k_b)
    anchor = pd.Series(np.where(is_close, s, np.nan)).shift(1).ffill().to_numpy()
    return s - anchor


@dataclass
class Panel:
    ps: PS
    idx: pd.DatetimeIndex
    d: np.ndarray  # deviation (log units)
    ra: np.ndarray  # simple return of leg A over the bar
    rb: np.ndarray
    fa: np.ndarray  # funding rate settled at the bar's close
    fb: np.ndarray
    live: np.ndarray  # both legs printed in the bar
    hedge: np.ndarray  # $ of B per $1 of A (long spread)
    X: np.ndarray  # (n, 4) lagged regressors
    force: np.ndarray  # bar indices of forced exits (US closes for letf), sorted
    day: np.ndarray  # day number per bar
    thin: str = "a"
    costs: dict = field(default_factory=dict)


def _fund_vec(sym: str, idx: pd.DatetimeIndex) -> np.ndarray:
    v = np.zeros(len(idx))
    fr = funding(sym)
    if len(fr):
        pos = idx.get_indexer(pd.DatetimeIndex(fr.event_ts) - BAR)
        ok = pos >= 0
        np.add.at(v, pos[ok], fr.rate.to_numpy(float)[ok])
    return v


def build(ps: PS, end: str | None = None) -> Panel:
    A, B = klines(ps.a), klines(ps.b)
    lo, hi = max(A.index.min(), B.index.min()), min(A.index.max(), B.index.max())
    if end:
        hi = min(hi, pd.Timestamp(end, tz="UTC") - BAR)
    idx = pd.date_range(lo, hi, freq=BAR, tz="UTC")
    a, b = A.reindex(idx), B.reindex(idx)
    ac, bc = a.close.ffill().to_numpy(float), b.close.ffill().to_numpy(float)
    live = (a.close.notna() & b.close.notna()).to_numpy()
    fa, fb = _fund_vec(ps.a, idx), _fund_vec(ps.b, idx)
    ra = np.r_[0.0, ac[1:] / ac[:-1] - 1.0]
    rb = np.r_[0.0, bc[1:] / bc[:-1] - 1.0]
    force = np.array([], int)
    hedge = np.full(len(idx), -1.0)
    if ps.kind == "letf":
        fl = session_flags(idx, 5)
        ic = fl.is_close.to_numpy()
        d = letf_deviation(ac, bc, ic, ps.k_a, ps.k_b)
        force = np.flatnonzero(ic)
        hedge = -gearing(ac, ic, ps.k_a) / gearing(bc, ic, ps.k_b)
    elif ps.kind == "cal":
        tau = ((pd.Timestamp(ps.expiry, tz="UTC") - idx) / pd.Timedelta(days=365.25)).to_numpy(float)
        carry = pd.Series(fb).rolling(7 * DAY, min_periods=DAY).sum().to_numpy() * 365.0 / 7.0
        d = np.log(ac / bc) - carry * tau
    else:
        d = np.log(ac / bc)
    # regressors, lagged one bar
    lb = np.log(bc)
    btc = klines("BTCUSDT").close.reindex(idx).ffill()
    lbtc = np.log(btc.to_numpy(float))
    X = np.column_stack([
        pd.Series(fa - fb).rolling(DAY, min_periods=DAY // 2).sum().to_numpy(),
        lb - pd.Series(lb).shift(DAY).to_numpy(),
        np.sqrt(pd.Series(np.r_[0.0, np.diff(lb)] ** 2).rolling(DAY, min_periods=DAY // 2).sum().to_numpy()),
        lbtc - np.log(btc.rolling(30 * DAY, min_periods=DAY).max().to_numpy(float)),
    ])
    X = np.vstack([np.full((1, 4), np.nan), X[:-1]])
    va, vb = a.turnover.fillna(0).to_numpy(), b.turnover.fillna(0).to_numpy()
    thin = "a" if np.median(va[va > 0]) <= np.median(vb[vb > 0]) else "b"
    day = ((idx - idx[0].normalize()) // pd.Timedelta(days=1)).to_numpy().astype(int)
    p = Panel(ps, idx, d, ra, rb, fa, fb, live, hedge, X, force, day, thin)
    p.costs = {"a": leg_costs(ps.a), "b": leg_costs(ps.b)}
    p.costs["levels"] = level_costs(p.costs["a"], p.costs["b"], thin)
    return p


def robust_sigma(d: np.ndarray, w: int = DAY) -> np.ndarray:
    s = pd.Series(d)
    med = s.rolling(w, min_periods=w // 2).median()
    mad = (s - med).abs().rolling(w, min_periods=w // 2).median()
    return np.maximum((1.4826 * mad).shift(1).to_numpy(), 1e-5)


# ------------------------------------------------------------------------------------------------------------ models
def fit_mean(p: Panel, model: str, train: np.ndarray) -> np.ndarray:
    """m(t) for every bar, fitted on the boolean training mask (S, C) or causal (E)."""
    d = p.d
    if model == "S":
        ok = train & np.isfinite(d)
        return np.full(len(d), float(np.mean(d[ok])) if ok.any() else np.nan)
    if model == "C":
        Xc = np.column_stack([np.ones(len(d)), p.X])
        ok = train & np.isfinite(d) & np.isfinite(Xc).all(1)
        if ok.sum() < 50:
            return np.full(len(d), np.nan)
        mu, sd = Xc[ok, 1:].mean(0), Xc[ok, 1:].std(0)
        sd[sd == 0] = 1.0
        Z_ = Xc.copy()
        Z_[:, 1:] = (Xc[:, 1:] - mu) / sd
        beta, *_ = np.linalg.lstsq(Z_[ok], d[ok], rcond=None)
        return Z_ @ beta
    if model == "E":
        return pd.Series(d).ewm(halflife=FAMILY[p.ps.family]["hl"], min_periods=DAY // 2).mean().shift(1).to_numpy()
    raise ValueError(model)


# ------------------------------------------------------------------------------------------------------------ rule
def find_trades(e: np.ndarray, sig: np.ndarray, live: np.ndarray, z: float, T: int, lo: int, hi: int,
                force: np.ndarray | None = None) -> list[tuple[int, int, int]]:
    """(signal bar i, exit-fill bar x, side) inside [lo, hi). Entry fills at i+1 (both legs must print in i and i+1);
    the exit signal j (cross of 0, time stop, forced close) fills at the first bar >= j+1 where both legs print
    (<= hi-1), so no fill is booked on a stale last price."""
    zz = e / sig
    nxt = np.r_[live[1:], False]
    with np.errstate(invalid="ignore"):
        cand = np.flatnonzero((np.abs(zz) > z) & live & nxt & np.isfinite(zz))
    cand = cand[(cand >= lo) & (cand < hi - 3)]
    lv = np.flatnonzero(live)
    if not len(cand):
        return []
    sg = np.sign(np.nan_to_num(e))
    chg = np.flatnonzero(sg[1:] != sg[:-1]) + 1
    out = []
    k = 0
    while k < len(cand):
        i = int(cand[k])
        c = np.searchsorted(chg, i, side="right")
        j = min(int(chg[c]) if c < len(chg) else hi, i + T, hi - 2)
        if force is not None and len(force):
            f = np.searchsorted(force, i, side="right")
            if f < len(force):
                j = min(j, int(force[f]))
        q = np.searchsorted(lv, j + 1)
        x = min(int(lv[q]) if q < len(lv) else hi - 1, hi - 1)
        out.append((i, x, -int(np.sign(e[i]))))
        k = int(np.searchsorted(cand, x - 1, side="right"))
    return out


def run_rule(p: Panel, e: np.ndarray, sig: np.ndarray, z: float, T: int, lo: int, hi: int) -> dict:
    """Per-day arrays over the whole day range: gross bp, A-notional fills, B-notional fills; trade count, hold bars."""
    n = len(e)
    tr = find_trades(e, sig, p.live, z, T, lo, hi, p.force if p.ps.kind == "letf" else None)
    nd = int(p.day[-1]) + 1
    if not tr:
        z0 = np.zeros(nd)
        return {"gross": z0, "fa": z0, "fb": z0, "n": 0, "hold": 0}
    I = np.array([t[0] for t in tr])
    J = np.array([t[1] for t in tr]) - 1  # exit fill bar - 1
    S = np.array([t[2] for t in tr], float)
    h = p.hedge[I + 1]
    h = np.where(np.isfinite(h), h, -1.0)
    posA, posB = np.zeros(n + 2), np.zeros(n + 2)
    np.add.at(posA, I + 2, S)
    np.add.at(posA, J + 2, -S)
    np.add.at(posB, I + 2, S * h)
    np.add.at(posB, J + 2, -S * h)
    posA, posB = np.cumsum(posA)[:n], np.cumsum(posB)[:n]
    bar = 1e4 * (posA * p.ra + posB * p.rb - posA * p.fa - posB * p.fb)
    fA, fB = np.zeros(n), np.zeros(n)
    np.add.at(fA, I + 1, 1.0)
    np.add.at(fA, J + 1, 1.0)
    np.add.at(fB, I + 1, np.abs(h))
    np.add.at(fB, J + 1, np.abs(h))
    return {"gross": np.bincount(p.day, bar, nd), "fa": np.bincount(p.day, fA, nd), "fb": np.bincount(p.day, fB, nd),
            "n": len(tr), "hold": int((J - I).sum())}


def net(r: dict, ca: float, cb: float) -> np.ndarray:
    return r["gross"] - r["fa"] * ca - r["fb"] * cb


# ------------------------------------------------------------------------------------------------------------ folds
def day_blocks(days: np.ndarray, K: int) -> list[np.ndarray]:
    """K contiguous groups of whole days."""
    u = np.unique(days)
    return [g for g in np.array_split(u, K) if len(g)]


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.r_[False, mask, False].astype(int)
    st = np.flatnonzero(np.diff(m) == 1)
    en = np.flatnonzero(np.diff(m) == -1)
    return list(zip(st.tolist(), en.tolist()))


def split_masks(p: Panel, hist: np.ndarray, blocks: list[np.ndarray], test_ids: tuple[int, ...], emb: int):
    test = np.isin(p.day, np.concatenate([blocks[t] for t in test_ids])) & hist
    train = hist & ~test
    for a, b in segments(test):
        train[max(0, a - emb):a] = False
        train[b:b + emb] = False
    return train, test


def kfold_splits(K: int) -> list[tuple[int, ...]]:
    return [(k,) for k in range(K)]


def cpcv_splits(K: int, k: int = 2) -> list[tuple[int, ...]]:
    return list(combinations(range(K), k))


# ------------------------------------------------------------------------------------------------------------ metrics
def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if len(x) < 3 or np.std(x, ddof=1) == 0:
        return 0.0
    return float(np.mean(x) / np.std(x, ddof=1) * math.sqrt(365))


def max_dd(x: np.ndarray) -> float:
    c = np.r_[0.0, np.cumsum(x)]
    return float(np.max(np.maximum.accumulate(c) - c))


def metrics(daily: np.ndarray, n: int, hold: int) -> dict:
    nd = max(len(daily), 1)
    return {"pnl": float(np.sum(daily)), "sharpe": sharpe(daily), "maxdd": max_dd(daily), "pos": bool(np.sum(daily) > 0),
            "rt_day": n / nd, "hold_h": hold / n * 5 / 60 if n else 0.0, "days": len(daily)}


def pbo(is_scores: np.ndarray, oos_scores: np.ndarray) -> float:
    """CSCV-style PBO over splits: share of splits where the training-best cell's OOS rank is at or below the median."""
    lam = []
    for s_is, s_oos in zip(is_scores, oos_scores):
        b = int(np.argmax(s_is))
        rank = (np.argsort(np.argsort(s_oos))[b] + 1) / (len(s_oos) + 1)
        lam.append(math.log(rank / (1 - rank)))
    return float(np.mean(np.array(lam) <= 0)) if lam else float("nan")
