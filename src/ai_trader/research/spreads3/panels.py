"""SPREADS3 panels: every candidate becomes a spreads2.core.Panel + ecmdtw.core.Legs, so the program's rules (S, E, ECM)
and the PAIRMETRICS fill engine run on it unchanged.

Frequencies
  yfd     one bar per trading day of either leg (forward-filled; live = both legs traded that day), P in USD.
  h1      the cash leg's yfinance 1h bars (US session); the Bybit leg is the 5m close at the cash bar's close time.
  bybit5  Bybit 5m grid: log / letf pairs through spreads2.core.build (our raw dir is prepended to C.RAW_DIRS);
          triangles and the perp-spot basis are built here.
Legs u (log space, USD): u = log P + er t (expense-ratio drift added back, t in years) so the theory spread is
d = u_A - u_B (beta 1); LETF d / u as SPREADS2 (implied index, re-anchored at the US close).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ai_trader.research.ecmdtw import core as E
from ai_trader.research.spreads2 import core as C
from ai_trader.research.spreads3 import data as D
from ai_trader.research.spreads3 import universe as U

if D.BDIR not in C.RAW_DIRS:  # process-local: lets C.build / C.klines / E.legs read the SPREADS3 Bybit files
    C.RAW_DIRS = (D.BDIR,) + tuple(C.RAW_DIRS)

CUT = C.CUT
END_DATE = pd.Timestamp("2026-12-08")
YEAR_S = 365.25 * 86400.0
FREQ = {  # robust-sigma window (bars), time stops (bars), EWMA half-life (bars), bar length (hours) for reporting
    "yfd": {"w": 60, "stops": (5, 10, 20), "hl": 20, "bar_h": 24.0, "stat_step": 1},
    "h1": {"w": 70, "stops": (7, 21, 70), "hl": 35, "bar_h": 1.0, "stat_step": 1},
}
B5_FAMILY = {"LETF": "LETF", "IDX": "CTRL", "CRYPTO5": "SAME"}
BORROW_B5 = {"BASIS_BTC": (0.0, 0.05)}  # perps carry funding, not borrow; shorting spot BTC on margin ~5 %/yr


@dataclass
class P3:
    cand: U.Cand
    p: C.Panel
    L: E.Legs
    sig: np.ndarray
    stops: tuple
    hl: int
    bar_h: float
    stat_step: int
    stale_a: np.ndarray
    stale_b: np.ndarray
    dt_years: np.ndarray  # calendar time of each bar (since the previous one), years
    carry: tuple  # (carry_a, borrow_a, carry_b, borrow_b)
    info: dict = field(default_factory=dict)

    @property
    def stale_thin(self) -> np.ndarray:
        return self.stale_a if self.p.thin == "a" else self.stale_b

    @property
    def hist(self) -> np.ndarray:
        return np.isfinite(self.p.d) & np.isfinite(self.L.uA) & np.isfinite(self.L.uB)


# ------------------------------------------------------------------------------------------------------------ costs
# Half-spread of a cash leg (decided 2026-12-09 after the input check, before screening; diary "SPREADS3 cost inputs"):
# the Abdi-Ranaldo daily estimator gave 24 bp for IBIT and 51 bp for ETHA (volatility noise), so it is kept only as a
# diagnostic. Primary: a dollar-volume tier, floored by half a tick where ticks are coarse (TWSE, HKEX, futures).
DV_TIERS = ((1e9, 0.5), (1e8, 1.0), (1e7, 2.5), (1e6, 7.5), (0.0, 20.0))  # median daily $ volume -> half-spread bp
TICKS = {"CL=F": 0.01, "RB=F": 0.0001, "HO=F": 0.0001, "ZS=F": 0.25, "ZM=F": 0.1, "ZL=F": 0.01, "GC=F": 0.1, "SI=F": 0.005}
FUT = frozenset(TICKS)
RAW_CLOSE = frozenset({"ADR", "DLC"})  # yfinance's dividend adjustment is wrong on some home lines (SHEL.L): use raw closes


def tick_size(tk: str, px: float) -> float:
    if tk in TICKS:
        return TICKS[tk]
    if tk.endswith(".TW"):
        return 5.0 if px >= 1000 else 1.0 if px >= 500 else 0.5 if px >= 100 else 0.1
    if tk.endswith(".HK"):
        return 0.5 if px >= 500 else 0.2 if px >= 200 else 0.1 if px >= 100 else 0.05 if px >= 20 else 0.01
    return 0.01


def tier_half_spread(tk: str, df: pd.DataFrame, usd_per_local: float = 1.0) -> float:
    x = df[df.index < pd.Timestamp("2026-07-01")]
    x = x[x.index >= pd.Timestamp("2024-01-01")] if len(x[x.index >= pd.Timestamp("2024-01-01")]) > 60 else x
    if not len(x):
        x = df
    if tk.endswith("-USD"):  # crypto reference prices (DEX / spot venues): the universe's fee carries the cost
        return 0.5
    px = float(x.close.median())
    floor = tick_size(tk, px) / (2 * px) * 1e4
    if tk in FUT:
        return max(0.5, floor)
    dv = float((x.close * x.volume).median()) * usd_per_local
    tier = next(v for lim, v in DV_TIERS if dv >= lim)
    return max(tier, floor)


def abdi_ranaldo_bp(df: pd.DataFrame, end: pd.Timestamp | None = None) -> float:
    """Half-spread (bp) from daily high / low / close (Abdi-Ranaldo 2017): s^2 = 4 E[(c_t - eta_t)(c_t - eta_t+1)],
    eta = mid-range in logs; 21-day windows, negative windows set to 0, median over windows before `end`."""
    x = df[(df.high > 0) & (df.low > 0) & (df.close > 0)]
    if end is not None:
        x = x[x.index < end]
    if len(x) < 30:
        return float("nan")
    c = np.log(x.close.to_numpy(float))
    eta = 0.5 * (np.log(x.high.to_numpy(float)) + np.log(x.low.to_numpy(float)))
    prod = 4 * (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
    m = pd.Series(prod).rolling(21, min_periods=15).mean().to_numpy()[20::21]
    s = np.sqrt(np.maximum(m[np.isfinite(m)], 0.0))
    return float(np.median(s) / 2 * 1e4) if len(s) else float("nan")


def cash_maker(c: U.Cand, side: str) -> float:
    """Commission and transaction taxes (stamp duty, sell tax) are paid on maker fills too; only Bybit perps (USDC_USDT
    is traded through the USDCUSDT perp) have a lower maker fee."""
    if c.pid == "USDC_USDT":
        return 2.0
    return getattr(c, f"fee_{side}")


def leg(fee: float, maker: float, hs: float, cls: str = "cash") -> dict:
    hs = float(hs) if np.isfinite(hs) else 1.0
    hs = max(hs, 0.5)
    return {"class": cls, "maker_fee": maker, "taker_fee": fee, "half_spread": hs, "taker": fee + max(1.0, hs),
            "maker": maker + C.AS_BP, "maker_vip": C.AS_BP, "maker_reb": -0.5 + C.AS_BP}


def bybit_leg(sym: str) -> dict:
    cls = C.fee_class(sym) if not sym.startswith("SPOT_") else "spot"
    mk, tk = C.FEES.get(cls, (10.0, 10.0))
    return leg(tk, mk, D.half_spread_bp(sym), cls)


def _set_costs(p: C.Panel, ca: dict, cb: dict) -> None:
    p.costs = {"a": ca, "b": cb}
    p.costs["levels"] = C.level_costs(ca, cb, p.thin)


def _legs(uA: np.ndarray, uB: np.ndarray, pA: np.ndarray, pB: np.ndarray) -> E.Legs:
    n = len(uA)
    return E.Legs(uA, uB, np.r_[np.nan, np.diff(uA)], np.r_[np.nan, np.diff(uB)], np.ones(n), np.ones(n), pA, pB)


def _day(idx: pd.DatetimeIndex) -> np.ndarray:
    return ((idx - idx[0].normalize()) // pd.Timedelta(days=1)).to_numpy().astype(int)


def _ret(x: np.ndarray) -> np.ndarray:
    return np.r_[0.0, x[1:] / x[:-1] - 1.0]


def _dt_years(idx: pd.DatetimeIndex) -> np.ndarray:
    """Calendar time since the previous bar in years (unit-safe: pandas 3 indexes may be in us, not ns)."""
    s = pd.Series(idx).diff().dt.total_seconds().fillna(0.0).to_numpy(float)
    return s / YEAR_S


def _panel(c: U.Cand, idx, ac, bc, uA, uB, live, fa=None, fb=None, thin="a", hedge=None, force=None,
           family="SAME", kind="log") -> C.Panel:
    n = len(idx)
    z = np.zeros(n)
    ps = C.PS(c.pid, c.a, c.b, family, kind=kind)
    return C.Panel(ps, idx, uA - uB, _ret(ac), _ret(bc), z if fa is None else fa, z.copy() if fb is None else fb, live,
                   np.full(n, -1.0) if hedge is None else hedge, np.full((n, 4), np.nan),
                   np.array([], int) if force is None else force, _day(idx), thin)


# ------------------------------------------------------------------------------------------------------------ yfd
def _leg_hs(expr: str, usd_per_local: float = 1.0) -> float:
    return max(tier_half_spread(x, D.yahoo_daily(x), usd_per_local) for x in expr.split("+"))


def _yleg(expr: str, kind: str, raw: bool = False) -> pd.DataFrame:
    """Daily frame (close, volume, dollar volume, high, low) for a leg expression (crack / crush composites)."""
    if kind == "crack" and "+" in expr:
        rb, ho = D.yahoo_daily("RB=F"), D.yahoo_daily("HO=F")
        j = rb.join(ho, how="inner", lsuffix="_rb", rsuffix="_ho")
        close = (2 * j.close_rb + j.close_ho) * 42.0 / 3.0
        vol = np.minimum(j.volume_rb, j.volume_ho)
        return pd.DataFrame({"close": close, "volume": vol, "dv": vol * close})
    if kind == "crush" and "+" in expr:
        zm, zl = D.yahoo_daily("ZM=F"), D.yahoo_daily("ZL=F")
        j = zm.join(zl, how="inner", lsuffix="_zm", rsuffix="_zl")
        close = 0.022 * j.close_zm + 0.11 * j.close_zl
        vol = np.minimum(j.volume_zm, j.volume_zl)
        return pd.DataFrame({"close": close, "volume": vol, "dv": vol * close})
    d = D.yahoo_daily(expr, raw=raw)
    if d.empty:
        return d
    out = d[["close", "volume", "high", "low"]].copy()
    if kind == "crush" and expr == "ZS=F":
        out[["close", "high", "low"]] = out[["close", "high", "low"]] / 100.0
    out["dv"] = out.volume * out.close
    return out


def _yfd(c: U.Cand) -> P3:
    raw = c.family in RAW_CLOSE
    A, B = _yleg(c.a, c.kind, raw), _yleg(c.b, c.kind, raw)
    if A.empty or B.empty:
        raise FileNotFoundError(f"{c.pid}: missing yfinance data")
    A = A[A.close > 0]
    B = B[B.close > 0]
    dates = A.index.union(B.index)
    start = max(A.index.min(), B.index.min(), pd.Timestamp(c.extra.get("start", "1990-01-01")))
    dates = dates[(dates >= start) & (dates < END_DATE)]
    a, b = A.reindex(dates), B.reindex(dates)
    crypto = c.family == "CRYPTOD"
    trad_a = a.close.notna() & ((a.volume > 0) | crypto)
    trad_b = b.close.notna() & ((b.volume > 0) | crypto)
    ac = a.close.ffill().to_numpy(float) / c.ratio_a
    bl = b.close.ffill().to_numpy(float) * c.scale_b
    if c.fx_b:
        fx = D.yahoo_daily(c.fx_b).close
        fx = fx[fx > 0].reindex(dates.union(fx.index)).ffill().reindex(dates).to_numpy(float)
        bc = bl / fx if c.fx_mode == "div" else bl * fx
    else:
        bc = bl
    idx = pd.DatetimeIndex(dates).tz_localize("UTC") + pd.Timedelta(hours=21)  # nominal US close
    t = (idx - idx[0]).total_seconds().to_numpy() / YEAR_S
    uA, uB = np.log(ac) + c.er_a * t, np.log(bc) + c.er_b * t
    live = (trad_a & trad_b).to_numpy() & np.isfinite(uA) & np.isfinite(uB)
    dva, dvb = a.dv.where(trad_a).median(), (b.dv * (bc / np.maximum(bl, 1e-12))).where(trad_b).median()
    thin = "a" if dva <= dvb else "b"
    p = _panel(c, idx, ac, bc, uA, uB, live, thin=thin, family="CTRL" if c.beta == "johansen" else "SAME")
    fxm = float(np.nanmedian(bc / np.maximum(bl, 1e-12)))  # USD per local unit (x scale) for the B leg's volume
    hsa, hsb = _leg_hs(c.a), _leg_hs(c.b, fxm / c.scale_b if c.fx_b else 1.0)
    ara = abdi_ranaldo_bp(A if "high" in A else _comp_hl(c.a, c.kind), END_DATE)
    arb = abdi_ranaldo_bp(B if "high" in B else _comp_hl(c.b, c.kind), END_DATE)
    _set_costs(p, leg(c.fee_a, cash_maker(c, "a"), hsa), leg(c.fee_b, cash_maker(c, "b"), hsb))
    f = FREQ["yfd"]
    return P3(c, p, _legs(uA, uB, ac, bc), C.robust_sigma(p.d, f["w"]), f["stops"], f["hl"], f["bar_h"], f["stat_step"],
              (~trad_a).to_numpy(), (~trad_b).to_numpy(), _dt_years(idx), (c.carry_a, c.borrow_a, c.carry_b, c.borrow_b),
              {"hs_a": hsa, "hs_b": hsb, "ar_hs_a": ara, "ar_hs_b": arb, "dv_a": float(dva), "dv_b": float(dvb),
               "raw_close": raw})


def _comp_hl(expr: str, kind: str) -> pd.DataFrame:
    """Composite legs: use the widest component's high / low / close for the spread estimator (conservative)."""
    comps = [x for x in expr.split("+")]
    best, frame = -1.0, pd.DataFrame()
    for x in comps:
        d = D.yahoo_daily(x)
        v = abdi_ranaldo_bp(d, END_DATE)
        if np.isfinite(v) and v > best:
            best, frame = v, d
    return frame


# ------------------------------------------------------------------------------------------------------------ h1
def _close_times(ts: pd.DatetimeIndex) -> pd.DatetimeIndex:
    et = ts.tz_convert("America/New_York")
    last = (et.hour == 15) & (et.minute == 30)
    return ts + pd.to_timedelta(np.where(last, 30, 60), unit="min")


def _h1(c: U.Cand) -> P3:
    H = D.yahoo_hourly(c.a)
    if H.empty:
        raise FileNotFoundError(f"{c.pid}: no 1h data for {c.a}")
    H = H[H.close > 0].copy()
    # yfinance 1h bars are not split-adjusted (ETHA's 1:3 reverse split in 2026-06): rescale each session by the
    # daily (split-adjusted) close / the session's last 1h close when they differ by more than 10 %
    Dd = D.yahoo_daily(c.a)
    if len(Dd):
        sess = pd.DatetimeIndex(H.index).tz_convert("America/New_York").normalize().tz_localize(None)
        last = H.close.groupby(sess).last()
        fac = (Dd.close.reindex(last.index) / last).where(lambda x: np.abs(np.log(x)) > 0.1, 1.0).fillna(1.0)
        H["close"] = H.close.to_numpy() * fac.reindex(sess).to_numpy()
    idx = _close_times(pd.DatetimeIndex(H.index))
    keep = idx < pd.Timestamp(END_DATE, tz="UTC")
    H, idx = H[keep], idx[keep]
    K = D.bybit5(c.b)
    st = K.index.min() + pd.Timedelta(minutes=5)
    m = idx >= st
    H, idx = H[m], idx[m]
    kc = K.close.reindex(K.index.union(idx - pd.Timedelta(minutes=5))).ffill()
    bc = kc.reindex(idx - pd.Timedelta(minutes=5)).to_numpy(float)
    kv = K.volume.reindex(idx - pd.Timedelta(minutes=5)).to_numpy(float) if "volume" in K else np.ones(len(idx))
    ac = H.close.to_numpy(float)
    fr = D.bybit_funding(c.b)
    fb = np.zeros(len(idx))
    if len(fr):
        pos = pd.DatetimeIndex(idx).searchsorted(pd.DatetimeIndex(fr.event_ts), side="left")
        ok = pos < len(idx)
        np.add.at(fb, pos[ok], fr.rate.to_numpy(float)[ok])
    t = (idx - idx[0]).total_seconds().to_numpy() / YEAR_S
    uA, uB = np.log(ac) + c.er_a * t, np.log(bc) + c.er_b * t
    stale_a = ~(H.volume.to_numpy(float) > 0)
    stale_b = ~(np.nan_to_num(kv) > 0)
    live = np.isfinite(uA) & np.isfinite(uB)
    dva = float(np.median(H.close * H.volume))
    turn = K.turnover if "turnover" in K else K.close * K.volume
    dvb = float(turn[turn > 0].median() * 12)
    thin = "a" if dva <= dvb else "b"
    p = _panel(c, pd.DatetimeIndex(idx), ac, bc, uA, uB, live, fb=fb, thin=thin)
    hsa = _leg_hs(c.a)
    _set_costs(p, leg(c.fee_a, cash_maker(c, "a"), hsa), bybit_leg(c.b))
    f = FREQ["h1"]
    return P3(c, p, _legs(uA, uB, ac, bc), C.robust_sigma(p.d, f["w"]), f["stops"], f["hl"], f["bar_h"], f["stat_step"],
              stale_a, stale_b, _dt_years(pd.DatetimeIndex(idx)), (c.carry_a, c.borrow_a, 0.0, 0.0),
              {"hs_a": hsa, "hs_b": p.costs["b"]["half_spread"], "dv_a_hour": dva, "dv_b_hour": dvb})


# ------------------------------------------------------------------------------------------------------------ bybit5
def _vol5(sym: str, idx: pd.DatetimeIndex) -> np.ndarray:
    k = D.bybit5(sym)
    col = "volume" if "volume" in k else "turnover"
    return k[col].reindex(idx).to_numpy(float)


def _fund5(sym: str, idx: pd.DatetimeIndex) -> np.ndarray:
    v = np.zeros(len(idx))
    fr = D.bybit_funding(sym)
    if len(fr):
        pos = idx.get_indexer(pd.DatetimeIndex(fr.event_ts) - C.BAR)
        ok = pos >= 0
        np.add.at(v, pos[ok], fr.rate.to_numpy(float)[ok])
    return v


def _b5_build(c: U.Cand) -> P3:
    fam = B5_FAMILY[c.family]
    stops, hl = C.FAMILY[fam]["stops"], C.FAMILY[fam]["hl"]
    if c.kind in ("log", "letf"):
        ps = C.PS(c.pid, c.a, c.b, fam, kind=c.kind, k_a=c.k_a, k_b=c.k_b)
        p = C.build(ps, end=str(END_DATE.date()))
        p.costs = {"a": bybit_leg(c.a), "b": bybit_leg(c.b)}
        p.costs["levels"] = C.level_costs(p.costs["a"], p.costs["b"], p.thin)
        L = E.legs(p)
        sa, sb = ~(np.nan_to_num(_vol5(c.a, p.idx)) > 0), ~(np.nan_to_num(_vol5(c.b, p.idx)) > 0)
    else:
        if c.kind == "tri" and c.pid == "ETHBTC_TRI":
            syms = ("ETHBTCUSDT", "ETHUSDT", "BTCUSDT")
        elif c.kind == "tri":
            syms = ("BTCUSDT", "BTCPERP", "USDCUSDT")
        else:
            syms = ("BTCUSDT", "SPOT_BTCUSDT")
        K = {s: D.bybit5(s) for s in syms}
        lo = max(k.index.min() for k in K.values())
        hi = min(min(k.index.max() for k in K.values()), pd.Timestamp(END_DATE, tz="UTC") - C.BAR)
        idx = pd.date_range(lo, hi, freq=C.BAR, tz="UTC")
        cl = {s: K[s].close.reindex(idx) for s in syms}
        live = np.logical_and.reduce([cl[s].notna().to_numpy() for s in syms])
        px = {s: cl[s].ffill().to_numpy(float) for s in syms}
        vol = {s: np.nan_to_num(_vol5(s, idx)) for s in syms}
        fu = {s: (_fund5(s, idx) if not s.startswith("SPOT_") else np.zeros(len(idx))) for s in syms}
        if c.pid == "ETHBTC_TRI":
            ac, bc = px["ETHBTCUSDT"], px["ETHUSDT"] / px["BTCUSDT"]
            rb = _ret(px["ETHUSDT"]) - _ret(px["BTCUSDT"])
            fa, fb = fu["ETHBTCUSDT"], fu["ETHUSDT"] - fu["BTCUSDT"]
            sa, sb = vol["ETHBTCUSDT"] <= 0, (vol["ETHUSDT"] <= 0) | (vol["BTCUSDT"] <= 0)
            la, l1, l2 = bybit_leg("ETHBTCUSDT"), bybit_leg("ETHUSDT"), bybit_leg("BTCUSDT")
            lb = leg(l1["taker_fee"] + l2["taker_fee"], l1["maker_fee"] + l2["maker_fee"],
                     max(1.0, l1["half_spread"]) + max(1.0, l2["half_spread"]), "crypto")
        elif c.pid == "USDC_TRI":
            ac, bc = px["BTCUSDT"], px["BTCPERP"] * px["USDCUSDT"]
            rb = _ret(px["BTCPERP"]) + _ret(px["USDCUSDT"])
            fa, fb = fu["BTCUSDT"], fu["BTCPERP"] + fu["USDCUSDT"]
            sa, sb = vol["BTCUSDT"] <= 0, (vol["BTCPERP"] <= 0) | (vol["USDCUSDT"] <= 0)
            la, l1, l2 = bybit_leg("BTCUSDT"), bybit_leg("BTCPERP"), bybit_leg("USDCUSDT")
            lb = leg(l1["taker_fee"] + l2["taker_fee"], l1["maker_fee"] + l2["maker_fee"],
                     max(1.0, l1["half_spread"]) + max(1.0, l2["half_spread"]), "crypto")
        else:  # BASIS_BTC
            ac, bc = px["BTCUSDT"], px["SPOT_BTCUSDT"]
            rb = _ret(bc)
            fa, fb = fu["BTCUSDT"], np.zeros(len(idx))
            sa, sb = vol["BTCUSDT"] <= 0, vol["SPOT_BTCUSDT"] <= 0
            la = bybit_leg("BTCUSDT")
            lb = leg(c.fee_b, c.maker_b, D.half_spread_bp("SPOT_BTCUSDT"), "spot")
        uA, uB = np.log(ac), np.log(bc)
        thin = "a" if sa.mean() >= sb.mean() else "b"
        p = _panel(c, idx, ac, bc, uA, uB, live, fa=fa, fb=fb, thin=thin, family=fam)
        p.rb = rb
        _set_costs(p, la, lb)
        L = _legs(uA, uB, ac, bc)
    sig = C.robust_sigma(p.d)
    ca, ba = 0.0, 0.0
    cb, bb = 0.0, 0.0
    if c.pid in BORROW_B5:
        ba, bb = BORROW_B5[c.pid]
    return P3(c, p, L, sig, stops, hl, 5 / 60, 12, np.asarray(sa, bool), np.asarray(sb, bool), _dt_years(p.idx),
              (ca, ba, cb, bb), {"hs_a": p.costs["a"]["half_spread"], "hs_b": p.costs["b"]["half_spread"]})


def build(pid: str) -> P3:
    c = U.BY_ID[pid]
    if c.src == "yfd":
        return _yfd(c)
    if c.src == "h1":
        return _h1(c)
    return _b5_build(c)




def johansen_d(P: P3, mask: np.ndarray) -> tuple[float, np.ndarray]:
    """Training-window Johansen beta and the spread u_A - beta u_B (beta 1 for theory candidates)."""
    if P.cand.beta != "johansen":
        return 1.0, P.L.uA - P.L.uB
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    ok = mask & np.isfinite(P.L.uA) & np.isfinite(P.L.uB) & P.p.live
    Y = np.column_stack([P.L.uA[ok], P.L.uB[ok]])[:: P.stat_step]
    if len(Y) < 50:
        return 1.0, P.L.uA - P.L.uB
    v = coint_johansen(Y, det_order=0, k_ar_diff=1).evec[:, 0]
    beta = float(-v[1] / v[0])
    return beta, P.L.uA - beta * P.L.uB






__all__ = ["P3", "build", "johansen_d", "abdi_ranaldo_bp", "tier_half_spread", "FREQ", "CUT"]
