"""XSD: a beta-neutral defensive long-short cross-section (H-XSD-1..4, research/hypotheses.yaml block XSD).

Registered before any book was computed (diary "XSD/TRISK design registered before results", 2026-12-08). Research only:
no orders, nothing in live code, data/live, risk limits or the desk contract. The LLM decision layer is not tested here.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsd_study panel        # lake + cache panels (light)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsd_study insample     # grids, llm_in_sample only
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsd_study final [--record]   # gate, holdout read once

Book (block header in the registry): weekly, signal at Monday 00:00 UTC from complete daily bars, execution at the Monday
01:00 1h close; long the best bucket, short the worst, legs scaled to be beta-neutral to BTC (90-day shrunk beta), short
gross <= 50%, per-name caps, residual beta hedged with BTC; squeeze buy-stop on shorts checked on 1h highs; live costs
(maker peg entries, taker + tier slip exits, tier stop slip); funding at every settlement, both ways. P&L is a simple-return
dollar P&L in units of the rebalance gross (1), split by date into llm_in_sample (< 2026-07-01) and clean_holdout.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "xsd"
PANEL_DIR = OUT
AS_OF = datetime(2026, 12, 8, tzinfo=UTC)
AS_MS = int(AS_OF.timestamp() * 1000)
CUTOFF = date(2026, 7, 1)
EPOCH = date(1970, 1, 1)
H_MS, DAY_MS = 3_600_000, 86_400_000
SEED = 20261208
N_BOOT, BLOCK = 5000, 20.0
NW_LAG = 5

UNIVERSE_L = ("BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
              "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT").split()
NON_CRYPTO = {"SPYUSDT", "XAUTUSDT", "PAXGUSDT", "XAUUSDT", "XAGUSDT", "CLUSDT", "BZUSDT", "USD1USDT"}
MIN_TURNOVER = 20e6
MIN_NAMES = 9
BETA_WIN, BETA_SHRINK = 90, 0.6
SHORT_GROSS_CAP, SHORT_NAME_CAP, LONG_NAME_CAP = 0.50, 0.15, 0.25
SIGW_LO, SIGW_HI = 0.10, 0.30
MAKER_BPS, PEG_BPS, TAKER_BPS = 2.0, 1.3, 5.5
TIERS = {  # name: (min turnover, taker slip bps, stop slip bps, live notional cap USD)
    "liquid": (100e6, 2.0, 10.0, 200.0),
    "mid": (20e6, 6.0, 25.0, 100.0),
    "illiquid": (0.0, 16.0, 60.0, 50.0),
}
MECH = {
    "LV": ("Betting-against-beta / lottery demand: leverage-constrained and retail traders overpay for high-vol coins and pay "
           "funding to hold them long; the low-vol leg is under-owned. Beta-neutral legs remove the market factor the trend "
           "sleeves own."),
    "Q": ("Persistent underperformance of young, illiquid, high-vol, drawn-down tokens (unlocks, dilution, lottery demand); the "
          "long leg holds coins with deep two-sided demand; funding paid by crowded junk longs accrues to the short leg."),
}


# ====================================================================== panels
@dataclass
class Panel:
    name: str
    syms: list[str]
    h0: int                      # event_ts ms of hour row 0 (a UTC midnight)
    O: np.ndarray                # (Hn, K) 1h open / high / low / close / turnover (NaN missing)
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    Cf: np.ndarray               # close forward-filled inside each symbol's life
    d0: int                      # day index (days since epoch) of daily row 0
    DC: np.ndarray               # (Dn, K) daily close (00:00 of D+1), complete days only
    DH: np.ndarray
    DL: np.ndarray
    DTO: np.ndarray
    first_day: np.ndarray        # (K,) first daily row with data
    launch_day: np.ndarray       # (K,) listing day index (instrument launchTime, else first bar)
    fund: dict = field(default_factory=dict)   # sym -> (settlement ms, rate)

    @property
    def K(self) -> int:
        return len(self.syms)

    def hour_of_ms(self, ms: int) -> int:
        return int((ms - self.h0) // H_MS)

    def day_row(self, day_index: int) -> int:
        return int(day_index - self.d0)


def _cap_duckdb() -> None:
    from ai_trader.research import port_study as P

    P._cap_duckdb()


def _launch_ms() -> dict[str, int]:
    p = ROOT / "data" / "research" / "ix" / "instruments.json"
    if not p.is_file():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {k: int(v.get("launchTime") or 0) for k, v in d.items() if isinstance(v, dict)}


def _assemble(name: str, rows: dict[str, pl.DataFrame], fund: dict) -> Panel:
    """rows: sym -> DataFrame(ts [open ms], open, high, low, close, turnover) of closed 1h bars."""
    syms = sorted(rows)
    tmin = min(int(r["ts"].min()) for r in rows.values())
    h0 = (tmin // DAY_MS) * DAY_MS
    Hn = int((AS_MS - h0) // H_MS)
    K = len(syms)
    arr = {k: np.full((Hn, K), np.nan) for k in ("open", "high", "low", "close", "turnover")}
    for j, s in enumerate(syms):
        r = rows[s]
        ix = ((r["ts"].to_numpy() - h0) // H_MS).astype(np.int64)
        ok = (ix >= 0) & (ix < Hn)
        for k in arr:
            arr[k][ix[ok], j] = r[k].to_numpy().astype(float)[ok]
    C = arr["close"]
    Cf = C.copy()
    for j in range(K):  # forward fill inside the life of the symbol
        v = Cf[:, j]
        idx = np.where(np.isfinite(v), np.arange(Hn), 0)
        np.maximum.accumulate(idx, out=idx)
        f = v[idx]
        first = np.argmax(np.isfinite(v)) if np.isfinite(v).any() else Hn
        f[:first] = np.nan
        Cf[:, j] = f
    Dn = Hn // 24
    shp = (Dn, 24, K)
    cnt = np.isfinite(C[: Dn * 24]).reshape(shp).sum(axis=1)
    full = cnt == 24
    DC = np.where(full, C[: Dn * 24].reshape(shp)[:, 23, :], np.nan)
    DH = np.where(full, np.nanmax(np.where(np.isfinite(arr["high"][: Dn * 24]), arr["high"][: Dn * 24], -np.inf).reshape(shp), axis=1), np.nan)
    DL = np.where(full, np.nanmin(np.where(np.isfinite(arr["low"][: Dn * 24]), arr["low"][: Dn * 24], np.inf).reshape(shp), axis=1), np.nan)
    DTO = np.where(full, np.nansum(np.nan_to_num(arr["turnover"][: Dn * 24]).reshape(shp), axis=1), np.nan)
    d0 = h0 // DAY_MS
    first_day = np.array([int(np.argmax(np.isfinite(DC[:, j]))) if np.isfinite(DC[:, j]).any() else Dn for j in range(K)])
    lm = _launch_ms()
    launch = np.array([min((lm.get(s) or 10**15) // DAY_MS - d0, first_day[j]) for j, s in enumerate(syms)])
    return Panel(name, syms, h0, arr["open"], arr["high"], arr["low"], C, Cf, d0, DC, DH, DL, DTO, first_day, launch, fund)


def build_lake_panel() -> Panel:
    from ai_trader.storage.lake import Lake

    _cap_duckdb()
    lake = Lake()
    rows = {}
    for s in UNIVERSE_L:
        b = lake.bars(s, "1h", AS_OF).select("event_ts", "close_ts", "open", "high", "low", "close", "turnover").sort("event_ts")
        b = b.filter(pl.col("close_ts") <= AS_OF)
        rows[s] = b.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), "open", "high", "low", "close", "turnover")
    f = lake.read_asof("funding", AS_OF, symbols=list(UNIVERSE_L), filters={"venue": "bybit"}).select("symbol", "event_ts", "rate")
    fund = {}
    for s in UNIVERSE_L:
        g = f.filter(pl.col("symbol") == s).unique("event_ts", keep="last").sort("event_ts")
        fund[s] = (g["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), g["rate"].cast(pl.Float64).to_numpy())
    return _assemble("lake_L", rows, fund)


def build_cache_panel() -> Panel:
    raw = ROOT / "data" / "research" / "xs_v4" / "raw"
    rows, fund = {}, {}
    for p in sorted(raw.glob("kline_*.parquet")):
        s = p.stem[len("kline_"):]
        if s in NON_CRYPTO:
            continue
        k = pl.read_parquet(p).filter(pl.col("ts") + H_MS <= AS_MS).unique("ts", keep="last").sort("ts")
        if k.height < 24 * 120:
            continue
        rows[s] = k.select("ts", "open", "high", "low", "close", "turnover")
        fp = raw / f"funding_{s}.parquet"
        if fp.is_file():
            g = pl.read_parquet(fp).filter(pl.col("ts") <= AS_MS).unique("ts", keep="last").sort("ts")
            fund[s] = (g["ts"].to_numpy().astype(np.int64), g["rate"].to_numpy().astype(float))
        else:
            fund[s] = (np.zeros(0, np.int64), np.zeros(0))
    return _assemble("cache_xs_v4", rows, fund)


def save_panel(p: Panel) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = PANEL_DIR / f"panel_{p.name}.npz"
    fm = {f"f_ms_{s}": p.fund[s][0] for s in p.syms}
    fr = {f"f_rt_{s}": p.fund[s][1] for s in p.syms}
    np.savez_compressed(path, syms=np.array(p.syms), h0=p.h0, O=p.O, H=p.H, L=p.L, C=p.C, Cf=p.Cf, d0=p.d0, DC=p.DC, DH=p.DH,
                        DL=p.DL, DTO=p.DTO, first_day=p.first_day, launch_day=p.launch_day, **fm, **fr)
    return path


def load_panel(name: str) -> Panel:
    z = np.load(PANEL_DIR / f"panel_{name}.npz", allow_pickle=False)
    syms = [str(s) for s in z["syms"]]
    fund = {s: (z[f"f_ms_{s}"], z[f"f_rt_{s}"]) for s in syms}
    return Panel(name, syms, int(z["h0"]), z["O"], z["H"], z["L"], z["C"], z["Cf"], int(z["d0"]), z["DC"], z["DH"], z["DL"], z["DTO"],
                 z["first_day"], z["launch_day"], fund)


# ====================================================================== signals at a rebalance (rows < r only)
def _nanstd(a: np.ndarray, min_n: int) -> np.ndarray:
    n = np.isfinite(a).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.nanstd(a, axis=0, ddof=1) if a.shape[0] > 1 else np.full(a.shape[1], np.nan)
    return np.where(n >= min_n, s, np.nan)


def _pct(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile (0..1] among mask & finite; NaN elsewhere."""
    out = np.full(len(x), np.nan)
    ok = mask & np.isfinite(x)
    if ok.sum() == 0:
        return out
    v = x[ok]
    order = v.argsort(kind="stable")
    ranks = np.empty(len(v))
    ranks[order] = np.arange(1, len(v) + 1)
    # average ties
    for u in np.unique(v):
        m = v == u
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    out[ok] = ranks / len(v)
    return out


@dataclass
class Signals:
    r: int                       # daily row of the rebalance day (Monday); uses rows < r
    elig: np.ndarray             # (K,) bool
    lv: dict                     # L -> (K,) sd of daily log returns
    s8: np.ndarray               # quality score (8 factors), higher = shittier
    s6: np.ndarray
    beta: np.ndarray             # shrunk beta to BTC
    sigw: np.ndarray             # weekly sigma for stops (clipped)
    medturn: np.ndarray          # trailing 30-day median daily turnover


def daily_logret(p: Panel) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.log(p.DC)
    R = np.full_like(lr, np.nan)
    R[1:] = lr[1:] - lr[:-1]
    return R


def signals_at(p: Panel, R: np.ndarray, pct_hist: np.ndarray, r: int, hist_days: int, btc_j: int) -> Signals:
    K = p.K
    w30 = slice(max(r - 30, 0), r)
    medturn = np.nanmedian(np.where(np.isfinite(p.DTO[w30]), p.DTO[w30], np.nan), axis=0) if r >= 20 else np.full(K, np.nan)
    n30 = np.isfinite(p.DTO[w30]).sum(axis=0)
    medturn = np.where(n30 >= 20, medturn, np.nan)
    burn = np.where(p.launch_day + p.d0 >= (date(2023, 1, 1) - EPOCH).days, 30, 14)
    eff_first = np.maximum(p.first_day, p.launch_day + burn)
    hist_ok = (r - eff_first) >= hist_days
    lv = {L: _nanstd(R[max(r - L, 0):r], int(0.8 * L)) for L in (30, 60, 90)}
    elig = hist_ok & (medturn >= MIN_TURNOVER) & np.isfinite(lv[60]) & np.isfinite(p.DC[r - 1])
    # quality factors (IX definitions), values known at the start of row r
    F = {}
    F["PERS"] = -np.nanmean(pct_hist[max(r - 30, 0):r], axis=0)
    F["PERS"] = np.where(np.isfinite(pct_hist[max(r - 30, 0):r]).sum(axis=0) >= 20, F["PERS"], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        F["MOM30"] = -np.log(p.DC[r - 1] / p.DC[r - 31]) if r >= 31 else np.full(K, np.nan)
        F["TURN"] = -np.log(medturn)
        il = np.abs(R[w30]) / np.where(p.DTO[w30] > 0, p.DTO[w30], np.nan)
        F["ILLIQ"] = np.log(np.where(np.isfinite(il).sum(axis=0) >= 20, np.nanmedian(il, axis=0), np.nan))
        F["RV"] = np.log(lv[30])
        rng = np.log(np.log(np.where(p.DH[w30] > p.DL[w30], p.DH[w30] / p.DL[w30], np.nan)))
        F["VOV"] = _nanstd(rng, 20)
        mx = np.nanmax(np.where(np.isfinite(p.DC[max(r - 180, 0):r]), p.DC[max(r - 180, 0):r], -np.inf), axis=0)
        n180 = np.isfinite(p.DC[max(r - 180, 0):r]).sum(axis=0)
        F["DD"] = np.where(n180 >= 30, -np.log(p.DC[r - 1] / mx), np.nan)
        F["AGE"] = -np.log(np.clip(r - p.launch_day, 1, None).astype(float))
    P8 = np.vstack([_pct(F[k], elig) for k in ("PERS", "MOM30", "AGE", "TURN", "ILLIQ", "RV", "VOV", "DD")])
    P6 = np.vstack([_pct(F[k], elig) for k in ("AGE", "TURN", "ILLIQ", "RV", "VOV", "DD")])
    with np.errstate(invalid="ignore"):
        s8 = np.where(np.isfinite(P8).sum(axis=0) >= 6, np.nanmean(P8, axis=0), np.nan)
        s6 = np.where(np.isfinite(P6).sum(axis=0) >= 5, np.nanmean(P6, axis=0), np.nan)
    # beta to BTC (90 daily log returns), shrunk
    win = R[max(r - BETA_WIN, 0):r]
    x = win[:, btc_j]
    beta = np.full(K, 1.0)
    for j in range(K):
        ok = np.isfinite(win[:, j]) & np.isfinite(x)
        if ok.sum() >= 60 and np.var(x[ok]) > 0:
            b = np.cov(win[ok, j], x[ok])[0, 1] / np.var(x[ok], ddof=1)
            beta[j] = BETA_SHRINK * b + (1 - BETA_SHRINK)
    beta[btc_j] = 1.0
    sigw = np.clip(lv[60] * math.sqrt(7), SIGW_LO, SIGW_HI)
    return Signals(r, elig & np.isfinite(s8), lv, s8, s6, beta, sigw, medturn)


def all_signals(p: Panel, hist_days: int) -> list[Signals]:
    """Signals at every Monday row with enough history (computed on the full history; P&L is split by date later)."""
    R = daily_logret(p)
    Dn = R.shape[0]
    pct_hist = np.full_like(R, np.nan)
    for t in range(Dn):
        m = np.isfinite(R[t])
        if m.sum() >= 3:
            pct_hist[t] = _pct(R[t], m)
    btc_j = p.syms.index("BTCUSDT")
    out = []
    for r in range(40, Dn + 1):
        day = p.d0 + r
        if (EPOCH + timedelta(days=int(day))).weekday() != 0:
            continue
        he = (day * DAY_MS - p.h0) // H_MS
        if he >= p.C.shape[0]:
            continue
        out.append(signals_at(p, R, pct_hist, r, hist_days, btc_j))
    return out


# ====================================================================== targets
@dataclass(frozen=True)
class Cell:
    rank: str                    # "LV30" / "LV60" / "LV90" / "S8" / "S6"
    frac: float
    m: float

    @property
    def key(self) -> str:
        return f"{self.rank}_f{self.frac:.2f}_m{self.m:g}"


def rank_values(sg: Signals, rank: str) -> np.ndarray:
    if rank.startswith("LV"):
        return sg.lv[int(rank[2:])]
    return sg.s8 if rank == "S8" else sg.s6


def tier_arrays(medturn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    slip, sslip, cap, names = [], [], [], []
    for v in medturn:
        nm = "liquid" if np.isfinite(v) and v >= TIERS["liquid"][0] else "mid" if np.isfinite(v) and v >= TIERS["mid"][0] else "illiquid"
        names.append(nm)
        slip.append(TIERS[nm][1])
        sslip.append(TIERS[nm][2])
        cap.append(TIERS[nm][3])
    return np.array(slip), np.array(sslip), np.array(cap), names


def book_weights(sg: Signals, cell: Cell, btc_j: int) -> tuple[np.ndarray, dict] | None:
    """Beta-neutral long-short weights (gross 1 before the BTC hedge); None when fewer than MIN_NAMES are eligible."""
    v = rank_values(sg, cell.rank)
    ok = sg.elig & np.isfinite(v)
    n = int(ok.sum())
    if n < MIN_NAMES:
        return None
    nb = max(2, int(math.floor(cell.frac * n)))
    idx = np.where(ok)[0]
    order = idx[np.argsort(v[idx], kind="stable")]
    lo, hi = order[:nb], order[-nb:]
    bL, bS = float(sg.beta[lo].mean()), float(sg.beta[hi].mean())
    cS = bL / (bL + bS) if bL + bS > 0 else 0.5
    cS = min(cS, SHORT_GROSS_CAP)
    cL = 1.0 - cS
    w = np.zeros(len(v))
    w[lo] = min(cL / nb, LONG_NAME_CAP)
    w[hi] = -min(cS / nb, SHORT_NAME_CAP)
    resid = float(w @ sg.beta)
    w[btc_j] -= resid   # BTC hedge of any beta left by the caps (BTC beta = 1)
    return w, {"n": n, "nb": nb, "cL": cL, "cS": cS, "beta_L": bL, "beta_S": bS, "hedge": -resid, "long": lo.tolist(), "short": hi.tolist()}


# ====================================================================== the engine
@dataclass
class SimResult:
    days: np.ndarray             # day indices (days since epoch)
    price: np.ndarray            # daily P&L from price moves
    cost: np.ndarray             # daily costs (positive = paid)
    funding: np.ndarray          # daily funding paid (positive = paid)
    W: np.ndarray                # (Dn, K) value weights at the start of each day
    info: dict

    @property
    def net(self) -> np.ndarray:
        return self.price - self.cost - self.funding


def simulate(p: Panel, plan: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]], *, all_taker: bool = False,
             keep_unchanged: bool = False, stop_longs: bool = False) -> SimResult:
    """plan: [(daily row r of the Monday, target notional w (K,) in capital units, stop distance d (K,) as a fraction of
    the entry, tiers (3, K): taker slip bps, stop slip bps, notional cap)]. Execution at the close of the 1h bar that opens
    at Monday 00:00 (closes 01:00). Shorts always carry their buy stop; longs a sell stop only with stop_longs.
    keep_unchanged: a name held on the same side and not stopped keeps its quantity and stop (no trade).
    Episodes (entry -> exit per name, with costs and funding) are tracked for the live configuration."""
    Hn, K = p.C.shape
    Dn = p.DC.shape[0]
    dayofh = (p.h0 // DAY_MS) + np.arange(Hn) // 24
    price_h, cost_h = np.zeros(Hn), np.zeros(Hn)
    fund_d = np.zeros(Dn + 2)
    q = np.zeros(K)
    stop = np.full(K, np.nan)
    slip_now = np.full(K, TIERS["illiquid"][1])
    sslip_now = np.full(K, TIERS["illiquid"][2])
    Wd = np.zeros((Dn, K))
    st = {"rebalances": 0, "stops_short": 0, "stops_long": 0, "turnover": 0.0, "trades": 0}
    episodes: list[dict] = []
    ep: dict[int, dict] = {}
    fms = [p.fund[s][0] for s in p.syms]
    frt = [p.fund[s][1] for s in p.syms]
    entry_bps = TAKER_BPS if all_taker else MAKER_BPS + PEG_BPS

    def close_ep(j: int, h: int, why: str, px: float) -> None:
        e = ep.pop(j, None)
        if e is not None:
            e.update(exit_h=h, why=why, exit=float(px))
            episodes.append(e)

    for i, (r, w, dstop, tiers) in enumerate(plan):
        he = int(((p.d0 + r) * DAY_MS - p.h0) // H_MS)
        if he >= Hn - 1:
            break
        hn = int(((p.d0 + plan[i + 1][0]) * DAY_MS - p.h0) // H_MS) if i + 1 < len(plan) else Hn - 1
        hn = min(hn, Hn - 1)
        px = p.C[he]
        tradable = np.isfinite(px)
        slip_now = np.where(np.isfinite(tiers[0]), tiers[0], slip_now)
        sslip_now = np.where(np.isfinite(tiers[1]), tiers[1], sslip_now)
        qn = np.where(tradable, np.where(w != 0, w / np.where(tradable, px, 1.0), 0.0), q)  # untradable: keep the old quantity
        if keep_unchanged:
            qn = np.where((np.sign(qn) == np.sign(q)) & (q != 0), q, qn)
        for j in np.where(qn != q)[0]:
            pj = float(px[j])
            old, new = q[j], qn[j]
            ex = TAKER_BPS + slip_now[j]
            if old != 0 and (np.sign(old) != np.sign(new) or new == 0):
                c_out, c_in = abs(old) * pj * ex / 1e4, abs(new) * pj * (ex if all_taker else entry_bps) / 1e4
            elif abs(new) > abs(old):
                c_out, c_in = 0.0, (abs(new) - abs(old)) * pj * (ex if all_taker else entry_bps) / 1e4
            else:
                c_out, c_in = (abs(old) - abs(new)) * pj * ex / 1e4, 0.0
            cost_h[he] += c_out + c_in
            st["turnover"] += abs(new - old) * pj
            st["trades"] += 1
            if j in ep:
                ep[j]["pnl"] -= c_out
                if new == 0 or np.sign(new) != np.sign(old):
                    close_ep(j, he, "rebalance", pj)
            if new != 0:
                if j not in ep:
                    ep[j] = {"sym": p.syms[j], "side": int(np.sign(new)), "entry_h": he, "entry": pj, "notional": float(abs(new) * pj), "pnl": 0.0}
                ep[j]["pnl"] -= c_in
                d = dstop[j]
                if new < 0 and np.isfinite(d):
                    stop[j] = pj * (1 + d)
                elif new > 0 and stop_longs and np.isfinite(d):
                    stop[j] = pj * (1 - d)
                else:
                    stop[j] = np.nan
            else:
                stop[j] = np.nan
        q = qn.copy()
        st["rebalances"] += 1
        if hn <= he:
            continue
        # ---- hold through hours (he, hn]
        nh = hn - he
        blk = slice(he + 1, hn + 1)
        Cb = p.Cf[blk]
        prev = np.vstack([p.Cf[he][None, :], Cb[:-1]])
        dC = np.nan_to_num(Cb - prev)
        stop_k = np.full(K, nh)          # hour offset of the stop fill (nh = none)
        for j in np.where((q != 0) & np.isfinite(stop))[0]:
            if q[j] < 0:
                hit = np.where(np.nan_to_num(p.H[blk, j], nan=-np.inf) >= stop[j])[0]
            else:
                hit = np.where(np.nan_to_num(p.L[blk, j], nan=np.inf) <= stop[j])[0]
            if len(hit) == 0:
                continue
            k = int(hit[0])
            o = p.O[he + 1 + k, j]
            if not np.isfinite(o):
                o = stop[j]
            fill = max(stop[j], o) if q[j] < 0 else min(stop[j], o)
            dC[k, j] = fill - prev[k, j]
            stop_k[j] = k
            sc = abs(q[j]) * fill * (TAKER_BPS + slip_now[j] + sslip_now[j]) / 1e4
            cost_h[he + 1 + k] += sc
            st["stops_short" if q[j] < 0 else "stops_long"] += 1
            if j in ep:
                ep[j]["pnl"] -= sc
                ep[j]["_stop"] = (he + 1 + k, float(fill))
        rows = np.arange(nh)[:, None]
        alive = rows <= stop_k[None, :]          # position earns this hour's move (the stop hour up to the fill)
        held_end = rows < stop_k[None, :]        # still held at the hour's close (funding, start-of-day weights)
        contrib = np.where(alive, dC, 0.0) * q[None, :]
        price_h[blk] += contrib.sum(axis=1)
        csum = contrib.sum(axis=0)
        for j in list(ep):
            ep[j]["pnl"] += float(csum[j])
        # funding at settlements whose time is the close of an hour in (he, hn]
        t0, t1 = p.h0 + he * H_MS + H_MS, p.h0 + hn * H_MS + H_MS
        for j in np.where(q != 0)[0]:
            a, b = np.searchsorted(fms[j], t0, "right"), np.searchsorted(fms[j], t1, "right")
            if b <= a:
                continue
            ms = fms[j][a:b]
            hh = ((ms - H_MS - p.h0) // H_MS).astype(np.int64)
            k = np.clip(hh - he - 1, 0, nh - 1)
            pay = np.where(held_end[k, j], q[j] * p.Cf[np.clip(hh, 0, Hn - 1), j] * np.nan_to_num(frt[j][a:b]), 0.0)
            pay = np.nan_to_num(pay)
            np.add.at(fund_d, ((ms - 1) // DAY_MS - p.d0).astype(np.int64).clip(0, Dn + 1), pay)
            if j in ep:
                ep[j]["pnl"] -= float(pay.sum())
        # start-of-day weights inside the block
        for h in range(he + 1, hn + 1):
            if h % 24 == 0:
                dr = int(dayofh[h] - p.d0)
                if 0 <= dr < Dn:
                    Wd[dr] = np.nan_to_num(q * held_end[h - he - 1] * p.Cf[h - 1])
        for j in np.where(stop_k < nh)[0]:
            if j in ep:
                hs, f = ep[j].pop("_stop")
                close_ep(j, hs, "stop", f)
            q[j] = 0.0
            stop[j] = np.nan
    for j in list(ep):
        close_ep(j, Hn - 1, "end", float(p.Cf[Hn - 1, j]))
    st["episodes"] = episodes
    st["cost_total"] = float(cost_h.sum())
    st["fund_total"] = float(fund_d.sum())
    price_d = np.bincount((dayofh - p.d0).astype(np.int64), weights=price_h, minlength=Dn)[:Dn]
    cost_d = np.bincount((dayofh - p.d0).astype(np.int64), weights=cost_h, minlength=Dn)[:Dn]
    return SimResult(p.d0 + np.arange(Dn), price_d, cost_d, fund_d[:Dn], Wd, st)


# ====================================================================== plans
def plan_book(p: Panel, sigs: list[Signals], cell: Cell) -> tuple[list, list[dict]]:
    btc_j = p.syms.index("BTCUSDT")
    plan, meta = [], []
    for sg in sigs:
        res = book_weights(sg, cell, btc_j)
        slip, sslip, cap, _ = tier_arrays(sg.medturn)
        if res is None:
            w, info = np.zeros(p.K), {"n": int(sg.elig.sum()), "flat": True}
        else:
            w, info = res
        d = np.clip(cell.m * sg.sigw, 0.0, None)
        plan.append((sg.r, w, d, np.vstack([slip, sslip, cap])))
        meta.append({"r": sg.r, **{k: v for k, v in info.items() if k not in ("long", "short")}})
    return plan, meta


def plan_live(p: Panel, sigs: list[Signals], cell: Cell, n_long: int = 1, n_short: int = 1, max_loss: float = 2.0,
              stop_cap: float = 0.095, gross_cap: float = 400.0) -> tuple[list, list[dict]]:
    """The live configuration: n_long best and n_short worst eligible names; USD notionals sized so the worst case at the
    stop (distance + maker entry + taker exit + tier slip + tier stop slip) is <= max_loss per leg; the short side scaled
    to beta-neutral; tier notional caps; gross <= gross_cap."""
    plan, meta = [], []
    for sg in sigs:
        v = rank_values(sg, cell.rank)
        ok = sg.elig & np.isfinite(v)
        slip, sslip, cap, _ = tier_arrays(sg.medturn)
        d = np.minimum(cell.m * sg.sigw, stop_cap)
        w = np.zeros(p.K)
        if ok.sum() >= MIN_NAMES:
            idx = np.where(ok)[0]
            order = idx[np.argsort(v[idx], kind="stable")]
            lo, hi = order[:n_long], order[-n_short:]
            per_leg_cost = (MAKER_BPS + PEG_BPS + TAKER_BPS + slip + sslip) / 1e4
            nmax = max_loss / (d + per_leg_cost)            # USD notional per leg at the 2 USD worst case
            nmax = np.minimum(nmax, cap)
            # beta-neutral: n_long x N_L x beta_L = n_short x N_S x beta_S (equal notional within a side)
            bL, bS = float(sg.beta[lo].mean()), float(sg.beta[hi].mean())
            NL = float(min(nmax[lo].min(), nmax[hi].min() * (n_short * bS) / max(n_long * bL, 1e-9)))
            NS = NL * n_long * bL / max(n_short * bS, 1e-9)
            tot = n_long * NL + n_short * NS
            if tot > gross_cap:
                NL, NS = NL * gross_cap / tot, NS * gross_cap / tot
            w[lo] = NL
            w[hi] = -NS
            meta.append({"r": sg.r, "long": [p.syms[j] for j in lo], "short": [p.syms[j] for j in hi], "NL": NL, "NS": NS,
                         "beta_L": bL, "beta_S": bS, "d_long": float(d[lo].mean()), "d_short": float(d[hi].mean())})
        else:
            meta.append({"r": sg.r, "flat": True})
        plan.append((sg.r, w, d, np.vstack([slip, sslip, cap])))
    return plan, meta


# ====================================================================== statistics
def seg_mask(days: np.ndarray, seg: str) -> np.ndarray:
    cut = (CUTOFF - EPOCH).days
    last = (AS_OF.date() - EPOCH).days - 1
    return (days < cut) if seg == "llm_in_sample" else ((days >= cut) & (days <= last))


def sharpe(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365))


def nw_t(x: np.ndarray, lag: int = NW_LAG) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    u = x - x.mean()
    v = u @ u / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def p_one(t: float) -> float:
    from scipy.stats import norm

    return float(norm.sf(t)) if np.isfinite(t) else float("nan")


def boot_idx(n: int, rng: np.random.Generator, nb: int, block: float = BLOCK) -> np.ndarray:
    """Stationary bootstrap indices (nb, n), vectorised (as tf_retest.boot_idx)."""
    p = 1.0 / max(block, 1.0)
    start = rng.integers(0, n, size=(nb, n))
    new = rng.random((nb, n)) < p
    new[:, 0] = True
    pos = np.arange(n)[None, :]
    last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    return (np.take_along_axis(start, last, axis=1) + (pos - last)) % n


def corr_ub(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, nb: int = N_BOOT, block: float = BLOCK) -> tuple[float, float]:
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 10:
        return float("nan"), float("nan")
    c0 = float(np.corrcoef(a, b)[0, 1])
    cs = []
    for k in range(0, nb, 500):
        ix = boot_idx(len(a), rng, min(500, nb - k), block)
        A, B = a[ix], b[ix]
        A = A - A.mean(axis=1, keepdims=True)
        B = B - B.mean(axis=1, keepdims=True)
        cs.append((A * B).sum(axis=1) / np.sqrt((A * A).sum(axis=1) * (B * B).sum(axis=1)))
    return c0, float(np.nanpercentile(np.concatenate(cs), 95))


def max_dd(x: np.ndarray) -> float:
    c = np.cumsum(np.nan_to_num(x))
    return float((c - np.maximum.accumulate(np.r_[0.0, c])[1:]).min()) if len(c) else float("nan")


def cvar(x: np.ndarray, q: float = 0.05) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return float("nan")
    t = np.quantile(x, q)
    return float(x[x <= t].mean())


def stream_stats(x: np.ndarray, days: np.ndarray) -> dict:
    x = np.asarray(x, float)
    yrs = np.array([(EPOCH + timedelta(days=int(d))).year for d in days])
    t = nw_t(x)
    return {"days": int(np.isfinite(x).sum()), "mean_day": float(np.nanmean(x)), "sd_day": float(np.nanstd(x, ddof=1)),
            "sharpe": sharpe(x), "ann_ret": float(np.nanmean(x) * 365), "ann_vol": float(np.nanstd(x, ddof=1) * math.sqrt(365)),
            "nw_t": t, "p_one": p_one(t), "max_dd": max_dd(x), "cvar5": cvar(x),
            "by_year": {str(y): sharpe(x[yrs == y]) for y in sorted(set(yrs.tolist()))}}


# ====================================================================== spec A and context
def spec_streams() -> pl.DataFrame:
    """PORT's daily streams (vol-standardised as PORT): date, specA_z, specB_z, t4h_z, specA_raw, btc_r."""
    from ai_trader.research import port_study as P

    wide, _, ctx = P.load_streams()
    cols = [P.SPEC_A, P.SPEC_B, "trend_4h"]
    z = P.vol_std(wide, cols)
    return (z.rename({P.SPEC_A: "specA_z", P.SPEC_B: "specB_z", "trend_4h": "t4h_z"})
            .join(wide.select("date", pl.col(P.SPEC_A).alias("specA_raw")), on="date")
            .join(ctx.select("date", "btc_r"), on="date", how="left"))


def vol_std_stream(days: np.ndarray, x: np.ndarray) -> pl.DataFrame:
    from ai_trader.research import port_study as P

    df = pl.DataFrame({"date": [EPOCH + timedelta(days=int(d)) for d in days], "xsd": x})
    return P.vol_std(df, ["xsd"]).rename({"xsd": "xsd_z"}).join(df, on="date")


def corr_block(days: np.ndarray, x: np.ndarray, spec: pl.DataFrame, seg: str, rng: np.random.Generator) -> dict:
    s = vol_std_stream(days, x).join(spec, on="date", how="inner")
    s = s.filter(pl.col("date").map_elements(lambda d: (d < CUTOFF) == (seg == "llm_in_sample"), return_dtype=pl.Boolean))
    s = s.filter(pl.col("xsd_z").is_finite() & pl.col("specA_z").is_finite())
    a, b = s["xsd_z"].to_numpy(), s["specA_z"].to_numpy()
    c0, ub = corr_ub(a, b, rng)
    btc = s["btc_r"].to_numpy().astype(float)
    thr = np.nanquantile(btc, 0.10)
    sd = np.isfinite(btc) & (btc <= thr)
    cs = float(np.corrcoef(a[sd], b[sd])[0, 1]) if sd.sum() >= 5 else float("nan")
    cs_ub = corr_ub(a[sd], b[sd], rng, block=3.0)[1] if sd.sum() >= 10 else float("nan")

    def cc(u: str) -> float:
        v = s[u].to_numpy().astype(float)
        ok = np.isfinite(v) & np.isfinite(a)
        return float(np.corrcoef(a[ok], v[ok])[0, 1]) if ok.sum() > 10 else float("nan")

    return {"days": int(len(a)), "corr_specA": c0, "corr_specA_ub95": ub, "stress_days": int(sd.sum()), "stress_thr_btc_r": float(thr),
            "corr_specA_stress": cs, "corr_specA_stress_ub95": cs_ub, "corr_specB": cc("specB_z"), "corr_t4h": cc("t4h_z"),
            "corr_btc": cc("btc_r"), "stress_mean_xsd_z": float(np.nanmean(a[sd])), "stress_mean_specA_z": float(np.nanmean(b[sd]))}


# ====================================================================== grids
GRIDS = {
    "H-XSD-1": ("lake_L", 180, [Cell(f"LV{L}", f, m) for L in (30, 60, 90) for f in (1 / 3, 1 / 4) for m in (3.0, 4.0)]),
    "H-XSD-2": ("lake_L", 180, [Cell(s, f, m) for s in ("S8", "S6") for f in (1 / 3, 1 / 4) for m in (3.0, 4.0)]),
    "H-XSD-3": ("cache_xs_v4", 90, [Cell(s, f, m) for s in ("LV60", "S8") for f in (1 / 5, 1 / 3) for m in (3.0, 4.0)]),
}
PRIMARY = {"H-XSD-1": "LV60_f0.33_m3", "H-XSD-2": "S8_f0.33_m3", "H-XSD-3": "S8_f0.20_m3"}


def run_grid(hid: str, cache: dict | None = None) -> dict:
    pname, hist, cells = GRIDS[hid]
    cache = cache if cache is not None else {}
    if pname not in cache:
        p = load_panel(pname)
        cache[pname] = (p, all_signals(p, hist))
    p, sigs = cache[pname]
    out = {}
    for c in cells:
        plan, meta = plan_book(p, sigs, c)
        res = simulate(p, plan)
        out[c.key] = {"cell": c, "res": res, "meta": meta}
    return {"panel": p, "sigs": sigs, "cells": out}


def is_summary(g: dict) -> dict:
    rows = {}
    for k, v in g["cells"].items():
        res = v["res"]
        m = seg_mask(res.days, "llm_in_sample") & (np.abs(res.W).sum(axis=1) > 0).cumsum().astype(bool)
        x = res.net[m]
        rows[k] = {"sharpe": sharpe(x), "days": int(m.sum()), "mean_day": float(np.mean(x)), "nw_t": nw_t(x),
                   "sr_day": float(x.mean() / x.std(ddof=1)) if x.std(ddof=1) > 0 else float("nan")}
    return rows


def active_mask(res: SimResult) -> np.ndarray:
    """Days from the first day the book holds a position (the stream starts there)."""
    return (np.abs(res.W).sum(axis=1) > 0).cumsum().astype(bool)


def insample(write: bool = True) -> dict:
    cache: dict = {}
    summ = {}
    for hid in GRIDS:
        g = run_grid(hid, cache)
        s = is_summary(g)
        best = max(s, key=lambda k: s[k]["sharpe"] if np.isfinite(s[k]["sharpe"]) else -9)
        summ[hid] = {"cells": s, "selected": best, "primary": PRIMARY[hid]}
        print(hid, "selected", best, json.dumps({k: round(v["sharpe"], 3) for k, v in s.items()}), flush=True)
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "insample_grid.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    return summ


# ====================================================================== gate, holdout, verdicts
def gate_card(hid: str, x: np.ndarray, days: np.ndarray, W: np.ndarray, p: Panel, variants: np.ndarray, var_sr: float, n_trials: int,
              mech: str) -> dict:
    from ai_trader.research import econ_gate as G

    R = np.full_like(p.DC, np.nan)
    R[1:] = p.DC[1:] / p.DC[:-1] - 1
    rows = (days - p.d0).astype(np.int64)
    Rt = np.nan_to_num(R[rows])
    spec = G.GateSpec(name=f"{hid}:llm_in_sample", horizon=1, step=1, expected_sign=1, mechanism=mech, family="XSD", hypothesis=hid,
                      n_trials=n_trials, n_boot=999, n_placebo=499)
    ds = [EPOCH + timedelta(days=int(d)) for d in days]
    card = G.strategy_gate(x, spec, dates=ds, positions=W, returns=Rt, variants=variants, var_sr=var_sr)
    card["segment"] = "llm_in_sample"
    G.write_card(card, OUT / "cards" / f"{hid}_llm_in_sample.json")
    return card


def verdict_rows(isr: dict, hor: dict, gate_v: str) -> tuple[str, str]:
    c_is, c_ho = isr["corr"], hor["corr"]
    corr_ok_is = c_is["corr_specA_ub95"] < 0.30 and (not np.isfinite(c_is["corr_specA_stress"]) or c_is["corr_specA_stress"] < 0.30)
    is_ok = isr["stats"]["p_one"] < 0.05 and isr["stats"]["mean_day"] > 0 and isr["dsr"]["dsr"] >= 0.95 and corr_ok_is
    is_bad = isr["stats"]["sharpe"] <= 0 or c_is["corr_specA"] >= 0.30
    v_is = "supports" if is_ok else "contradicts" if is_bad else "inconclusive"
    corr_ok_ho = c_ho["corr_specA"] < 0.30 and (not np.isfinite(c_ho["corr_specA_stress"]) or c_ho["corr_specA_stress"] < 0.30)
    ho_ok = is_ok and hor["stats"]["mean_day"] > 0 and hor["p_holm"] < 0.05 and corr_ok_ho
    ho_bad = hor["stats"]["sharpe"] <= 0 or c_ho["corr_specA"] >= 0.30
    v_ho = "supports" if ho_ok else "contradicts" if ho_bad else "inconclusive"
    if gate_v == "fail":
        v_is = "inconclusive" if v_is == "supports" else v_is
        v_ho = "inconclusive" if v_ho == "supports" else v_ho
    return v_is, v_ho


def capacity(p: Panel, sigs: list[Signals], meta: list[dict], plan: list) -> dict:
    """Gross notional at which every traded leg is <= 1% of its trailing 30-day median daily turnover (median and 10th pct
    across rebalances), and IX volume-law slippage at 100 / 1000 USD per leg for the median name."""
    caps = []
    for (r, w, _, _), sg in zip(plan, sigs, strict=True):
        nz = np.abs(w) > 0
        if not nz.any():
            continue
        caps.append(float(np.nanmin(0.01 * sg.medturn[nz] / np.abs(w[nz]))))
    caps = np.array(caps)
    return {"gross_at_1pct_adv_median": float(np.nanmedian(caps)) if len(caps) else None,
            "gross_at_1pct_adv_p10": float(np.nanpercentile(caps, 10)) if len(caps) else None}


def final(record: bool = False) -> dict:
    from ai_trader.research import econ_gate as G

    rng = np.random.default_rng(SEED)
    spec = spec_streams()
    cache: dict = {}
    res_all: dict = {"as_of": AS_OF.isoformat(), "hyp": {}}
    grids = {}
    for hid in GRIDS:
        g = run_grid(hid, cache)
        grids[hid] = g
        s = is_summary(g)
        sel = max(s, key=lambda k: s[k]["sharpe"] if np.isfinite(s[k]["sharpe"]) else -9)
        p = g["panel"]
        cellres = g["cells"][sel]["res"]
        act = active_mask(cellres)
        mis = seg_mask(cellres.days, "llm_in_sample") & act
        mho = seg_mask(cellres.days, "clean_holdout") & act
        V = np.column_stack([g["cells"][k]["res"].net for k in g["cells"]])
        Vis = V[mis]
        srs = [v.mean() / v.std(ddof=1) for v in Vis.T if v.std(ddof=1) > 0]
        var_sr = float(np.var(srs, ddof=1))
        x_is = cellres.net[mis]
        dsr = G.deflated_sharpe(x_is, len(g["cells"]), var_sr)
        mech = MECH["LV"] if g["cells"][sel]["cell"].rank.startswith("LV") else MECH["Q"]
        card = gate_card(hid, x_is, cellres.days[mis], cellres.W[mis], p, Vis, var_sr, len(g["cells"]), mech)
        print(G.summary_line(card), flush=True)
        isr = {"selected": sel, "stats": stream_stats(x_is, cellres.days[mis]), "dsr": dsr, "var_sr_day": var_sr,
               "corr": corr_block(cellres.days[mis], x_is, spec, "llm_in_sample", rng), "gate": card["verdict"], "gate_checks": card["checks"],
               "grid_is_sharpe": {k: v["sharpe"] for k, v in s.items()}, "primary": PRIMARY[hid],
               "primary_is": s.get(PRIMARY[hid]),
               "cost_share": float(cellres.cost[mis].sum() / max(abs(cellres.price[mis].sum()), 1e-12)),
               "costs_total": float(cellres.cost[mis].sum()), "funding_total": float(cellres.funding[mis].sum()),
               "price_total": float(cellres.price[mis].sum())}
        # all-taker sensitivity (in-sample)
        plan, meta = plan_book(p, g["sigs"], g["cells"][sel]["cell"])
        tk = simulate(p, plan, all_taker=True)
        isr["all_taker_sharpe"] = sharpe(tk.net[mis])
        isr["capacity"] = capacity(p, g["sigs"], meta, plan)
        isr["realised_beta_btc"] = _beta_btc(p, cellres, mis)
        isr["stops_short"] = cellres.info["stops_short"]
        isr["rebalances"] = cellres.info["rebalances"]
        isr["turnover_per_rebalance"] = cellres.info["turnover"] / max(cellres.info["rebalances"], 1)
        isr["names_eligible_median"] = float(np.median([m["n"] for m in meta]))
        # ---- the holdout, read once for the selected cell
        x_ho = cellres.net[mho]
        hor = {"stats": stream_stats(x_ho, cellres.days[mho]), "corr": corr_block(cellres.days[mho], x_ho, spec, "clean_holdout", rng),
               "all_taker_sharpe": sharpe(tk.net[mho]), "realised_beta_btc": _beta_btc(p, cellres, mho),
               "costs_total": float(cellres.cost[mho].sum()), "funding_total": float(cellres.funding[mho].sum()),
               "price_total": float(cellres.price[mho].sum())}
        res_all["hyp"][hid] = {"llm_in_sample": isr, "clean_holdout": hor, "panel": p.name}
        np.save(OUT / f"stream_{hid}.npy", np.vstack([cellres.days, cellres.net, cellres.price, cellres.cost, cellres.funding]))
    # ---- H-XSD-4: the live configuration on the better of H-XSD-1 / H-XSD-2
    pick = max(("H-XSD-1", "H-XSD-2"), key=lambda h: res_all["hyp"][h]["llm_in_sample"]["stats"]["sharpe"])
    selk = res_all["hyp"][pick]["llm_in_sample"]["selected"]
    g = grids[pick]
    p, sigs = g["panel"], g["sigs"]
    cell = g["cells"][selk]["cell"]
    live = {}
    for nm, (nl, ns) in {"1x1": (1, 1), "2x1": (2, 1), "2x2": (2, 2)}.items():
        plan, meta = plan_live(p, sigs, cell, nl, ns)
        r = simulate(p, plan, keep_unchanged=True, stop_longs=True)
        live[nm] = (r, meta)
    r, meta = live["1x1"]
    act = active_mask(r)
    mis, mho = seg_mask(r.days, "llm_in_sample") & act, seg_mask(r.days, "clean_holdout") & act
    # V[SR] across the 20 cells of H-XSD-1/2 (in-sample)
    srs = []
    for h in ("H-XSD-1", "H-XSD-2"):
        for v in grids[h]["cells"].values():
            xx = v["res"].net[seg_mask(v["res"].days, "llm_in_sample") & active_mask(v["res"])]
            srs.append(xx.mean() / xx.std(ddof=1))
    var_sr = float(np.var(srs, ddof=1))
    x_is = r.net[mis]
    dsr = G.deflated_sharpe(x_is, 20, var_sr)
    card = gate_card("H-XSD-4", x_is, r.days[mis], r.W[mis], p, None, var_sr, 20, MECH["LV"] if cell.rank.startswith("LV") else MECH["Q"])
    print(G.summary_line(card), flush=True)
    eps = r.info["episodes"]
    isr = {"from": pick, "cell": selk, "stats": stream_stats(x_is, r.days[mis]), "dsr": dsr, "var_sr_day": var_sr,
           "corr": corr_block(r.days[mis], x_is, spec, "llm_in_sample", rng), "gate": card["verdict"], "gate_checks": card["checks"],
           **_live_desc(r, meta, eps, mis, p)}
    x_ho = r.net[mho]
    hor = {"stats": stream_stats(x_ho, r.days[mho]), "corr": corr_block(r.days[mho], x_ho, spec, "clean_holdout", rng), **_live_desc(r, meta, eps, mho, p)}
    desc = {}
    for nm in ("2x1", "2x2"):
        rr, mm = live[nm]
        a2 = active_mask(rr)
        desc[nm] = {sg: {"sharpe": sharpe(rr.net[seg_mask(rr.days, sg) & a2]), "usd_per_week": float(np.nanmean(rr.net[seg_mask(rr.days, sg) & a2]) * 7),
                         "max_dd_usd": max_dd(rr.net[seg_mask(rr.days, sg) & a2])} for sg in ("llm_in_sample", "clean_holdout")}
    res_all["hyp"]["H-XSD-4"] = {"llm_in_sample": isr, "clean_holdout": hor, "panel": p.name, "descriptive_books": desc}
    np.save(OUT / "stream_H-XSD-4.npy", np.vstack([r.days, r.net, r.price, r.cost, r.funding]))
    # ---- Holm within XSD per segment, verdicts
    from ai_trader.research.econ_gate import holm

    for sg in ("llm_in_sample", "clean_holdout"):
        adj = holm({h: v[sg]["stats"]["p_one"] for h, v in res_all["hyp"].items()})
        for h in res_all["hyp"]:
            res_all["hyp"][h][sg]["p_holm"] = adj[h]
    for h, v in res_all["hyp"].items():
        v["verdicts"] = dict(zip(("llm_in_sample", "clean_holdout"), verdict_rows(v["llm_in_sample"], v["clean_holdout"], v["llm_in_sample"]["gate"]), strict=True))
        print(h, v["verdicts"], flush=True)
    (OUT / "results.json").write_text(json.dumps(res_all, indent=1, default=_js), encoding="utf-8")
    if record:
        record_all(res_all)
    return res_all


def _js(o):  # noqa: ANN001
    if isinstance(o, Cell):
        return o.key
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _beta_btc(p: Panel, res: SimResult, m: np.ndarray) -> float:
    j = p.syms.index("BTCUSDT")
    rows = (res.days - p.d0).astype(np.int64)
    b = np.full(len(rows), np.nan)
    ok = rows >= 1
    b[ok] = p.DC[rows[ok], j] / p.DC[rows[ok] - 1, j] - 1
    x, y = b[m], res.net[m]
    k = np.isfinite(x) & np.isfinite(y)
    return float(np.cov(y[k], x[k])[0, 1] / np.var(x[k], ddof=1)) if k.sum() > 20 else float("nan")


def _live_desc(r: SimResult, meta: list[dict], eps: list[dict], m: np.ndarray, p: Panel) -> dict:
    d0, d1 = int(r.days[m].min()), int(r.days[m].max())
    e = [x for x in eps if d0 <= (p.h0 + x["entry_h"] * H_MS) // DAY_MS <= d1]
    pnl = np.array([x["pnl"] for x in e]) if e else np.zeros(0)
    stops = [x for x in e if x.get("why") == "stop"]
    weeks = max(m.sum() / 7, 1)
    nl = [mm.get("NL") for mm in meta if "NL" in mm and d0 <= p.d0 + mm["r"] <= d1]
    ns = [mm.get("NS") for mm in meta if "NS" in mm and d0 <= p.d0 + mm["r"] <= d1]
    return {"usd_total": float(r.net[m].sum()), "usd_per_week": float(r.net[m].sum() / weeks), "max_dd_usd": max_dd(r.net[m]),
            "worst_day_usd": float(np.nanmin(r.net[m])), "episodes": len(e), "episodes_per_week": len(e) / weeks,
            "stop_rate": len(stops) / max(len(e), 1), "stop_rate_long": len([x for x in stops if x["side"] > 0]) / max(len([x for x in e if x["side"] > 0]), 1),
            "stop_rate_short": len([x for x in stops if x["side"] < 0]) / max(len([x for x in e if x["side"] < 0]), 1),
            "worst_episode_usd": float(pnl.min()) if len(pnl) else None, "episodes_worse_than_2usd": int((pnl < -2.0).sum()),
            "mean_episode_usd": float(pnl.mean()) if len(pnl) else None,
            "notional_long_median": float(np.median(nl)) if nl else None, "notional_short_median": float(np.median(ns)) if ns else None,
            "costs_usd": float(r.cost[m].sum()), "funding_usd": float(r.funding[m].sum())}


def record_all(res: dict) -> None:
    from ai_trader.research.hypotheses import record

    data = ("XSD book (src/ai_trader/research/xsd_study.py): lake Bybit 1h bars + funding as_of 2026-12-08T00:00Z (H-XSD-3: "
            "data/research/xs_v4/raw cache); weekly beta-neutral long-short, live costs + funding; spec A = PORT zoo_ensemble stream")
    for h, v in res["hyp"].items():
        for sg in ("llm_in_sample", "clean_holdout"):
            s = v[sg]
            m = {"panel": v["panel"], "stats": {k: s["stats"][k] for k in ("days", "mean_day", "sharpe", "ann_ret", "ann_vol", "nw_t", "p_one", "max_dd", "cvar5")},
                 "p_holm": s["p_holm"], "corr": s["corr"]}
            if sg == "llm_in_sample":
                m.update({"selected": s.get("selected") or s.get("cell"), "dsr": {k: s["dsr"].get(k) for k in ("dsr", "sr_ann", "sr0_ann", "psr0", "N")},
                          "econ_gate": s["gate"], "gate_card": f"data/research/xsd/cards/{h}_llm_in_sample.json"})
                if "grid_is_sharpe" in s:
                    m["grid_is_sharpe"] = s["grid_is_sharpe"]
                    m["primary_cell"] = s["primary"]
            for k in ("usd_per_week", "max_dd_usd", "stop_rate", "worst_episode_usd", "episodes_worse_than_2usd", "notional_long_median",
                      "notional_short_median", "all_taker_sharpe", "realised_beta_btc"):
                if k in s:
                    m[k] = s[k]
            record(h, sg, v["verdicts"][sg], m, data=data,
                   note="tested cell selected on llm_in_sample; holdout read once" + ("; membership of the cache chosen 2026-11-16 (survivorship)" if h == "H-XSD-3" else ""))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["panel", "insample", "final"])
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "panel":
        for b in (build_lake_panel, build_cache_panel):
            p = b()
            print(p.name, p.K, p.C.shape, save_panel(p), flush=True)
    elif a.cmd == "insample":
        insample()
    else:
        final(a.record)


if __name__ == "__main__":
    main()
